//! Typed embeddings client methods and DTOs for [`ServerClient`] (T-17.3).
//!
//! Calls `POST /v1/embeddings` with a single string or batch input and parses
//! the `OpenAI`-compatible response returned by `bitos-ai-api`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::error::{SdkError, SdkResult};
use crate::http::ServerClient;
use crate::types::InferenceBackend;

/// Input payload for `POST /v1/embeddings` (single string or batch of strings).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    /// Embed a single text.
    Single(String),
    /// Embed a batch of texts in order.
    Multiple(Vec<String>),
}

impl EmbeddingInput {
    /// Validate that the input is non-empty and contains no empty strings.
    fn validate(&self) -> SdkResult<()> {
        match self {
            Self::Single(text) => {
                if text.is_empty() {
                    return Err(SdkError::InvalidInput(
                        "input at index 0 must not be empty".to_owned(),
                    ));
                }
            }
            Self::Multiple(texts) => {
                if texts.is_empty() {
                    return Err(SdkError::InvalidInput("input must not be empty".to_owned()));
                }
                if let Some((index, _)) = texts.iter().enumerate().find(|(_, text)| text.is_empty())
                {
                    return Err(SdkError::InvalidInput(format!(
                        "input at index {index} must not be empty"
                    )));
                }
            }
        }
        Ok(())
    }
}

impl From<&str> for EmbeddingInput {
    fn from(value: &str) -> Self {
        Self::Single(value.to_owned())
    }
}

impl From<String> for EmbeddingInput {
    fn from(value: String) -> Self {
        Self::Single(value)
    }
}

impl From<&String> for EmbeddingInput {
    fn from(value: &String) -> Self {
        Self::Single(value.clone())
    }
}

impl From<Vec<String>> for EmbeddingInput {
    fn from(value: Vec<String>) -> Self {
        Self::Multiple(value)
    }
}

impl<'a> From<Vec<&'a str>> for EmbeddingInput {
    fn from(value: Vec<&'a str>) -> Self {
        Self::Multiple(value.into_iter().map(str::to_owned).collect())
    }
}

impl<'a> From<&'a [&'a str]> for EmbeddingInput {
    fn from(value: &'a [&'a str]) -> Self {
        Self::Multiple(value.iter().map(|text| (*text).to_owned()).collect())
    }
}

/// Optional parameters for [`ServerClient::embeddings`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EmbeddingOptions {
    /// Model identifier override; falls back to the client default model when unset.
    pub model: Option<String>,
    /// Pooling strategy (`mean` or `last_token`); server default is `mean`.
    pub pooling: Option<String>,
    /// Whether to L2-normalize vectors; server default is `true`.
    pub normalize: Option<bool>,
}

/// Single embedding object in a `POST /v1/embeddings` response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingObject {
    /// Object type, normally `embedding`.
    pub object: String,
    /// Index of the source input this vector corresponds to.
    pub index: usize,
    /// Embedding vector values.
    pub embedding: Vec<f32>,
}

/// Token usage reported by a `POST /v1/embeddings` response.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    /// Prompt tokens processed.
    pub prompt_tokens: usize,
    /// Total tokens processed.
    pub total_tokens: usize,
}

/// `OpenAI`-compatible response from `POST /v1/embeddings`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    /// Response object type, normally `list`.
    pub object: String,
    /// One embedding object per input text, preserving input order.
    pub data: Vec<EmbeddingObject>,
    /// Model identifier reported by the server.
    pub model: String,
    /// Token usage; defaults to zero when omitted by a server.
    #[serde(default)]
    pub usage: EmbeddingUsage,
}

impl ServerClient {
    /// Build the JSON request body for `POST /v1/embeddings`.
    fn build_embeddings_body(
        &self,
        input: &EmbeddingInput,
        options: &EmbeddingOptions,
    ) -> SdkResult<Vec<u8>> {
        input.validate()?;
        let mut payload = Map::new();
        match input {
            EmbeddingInput::Single(text) => {
                payload.insert("input".to_owned(), Value::String(text.clone()));
            }
            EmbeddingInput::Multiple(texts) => {
                payload.insert("input".to_owned(), json!(texts));
            }
        }
        let model = options
            .model
            .as_deref()
            .or_else(|| self.default_model())
            .filter(|model| !model.is_empty());
        if let Some(model) = model {
            payload.insert("model".to_owned(), Value::String(model.to_owned()));
        }
        if let Some(pooling) = &options.pooling {
            payload.insert("pooling".to_owned(), Value::String(pooling.clone()));
        }
        if let Some(normalize) = options.normalize {
            payload.insert("normalize".to_owned(), Value::Bool(normalize));
        }
        Ok(serde_json::to_vec(&Value::Object(payload))?)
    }

    /// Create embeddings for a single string or batch of strings (`POST /v1/embeddings`).
    ///
    /// # Errors
    /// Returns [`SdkError`] on empty/invalid input, transport failures, non-2xx
    /// HTTP statuses, or malformed responses.
    pub fn embeddings(
        &mut self,
        input: impl Into<EmbeddingInput>,
        options: &EmbeddingOptions,
    ) -> SdkResult<EmbeddingResponse> {
        let input = input.into();
        let body = self.build_embeddings_body(&input, options)?;
        let fallback_model = self.model_id().to_owned();
        let raw = self.send_request("POST", "/v1/embeddings", Some(&body), "application/json")?;
        parse_embedding_response(&raw, &fallback_model)
    }
}

/// Resolve the reported model name with a fallback.
fn model_or(value: Option<&Value>, fallback: &str) -> String {
    value
        .and_then(Value::as_str)
        .filter(|model| !model.is_empty())
        .map_or_else(|| fallback.to_owned(), str::to_owned)
}

/// Parse a token count from a JSON value, defaulting to zero.
fn json_count(value: Option<&Value>) -> usize {
    value
        .and_then(Value::as_u64)
        .map_or(0, |count| usize::try_from(count).unwrap_or(usize::MAX))
}

/// Parse an `OpenAI`-compatible embeddings response.
fn parse_embedding_response(body: &[u8], fallback_model: &str) -> SdkResult<EmbeddingResponse> {
    let value: Value = serde_json::from_slice(body)?;
    let object = value
        .get("object")
        .and_then(Value::as_str)
        .unwrap_or("list")
        .to_owned();
    let raw_data = value
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| SdkError::Protocol("embeddings response missing 'data' array".to_owned()))?;
    let mut data = Vec::with_capacity(raw_data.len());
    for (position, entry) in raw_data.iter().enumerate() {
        let object = entry
            .get("object")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                SdkError::Protocol(format!(
                    "embeddings response data[{position}] missing string 'object'"
                ))
            })?
            .to_owned();
        let index = entry.get("index").and_then(Value::as_u64).ok_or_else(|| {
            SdkError::Protocol(format!(
                "embeddings response data[{position}] missing integer 'index'"
            ))
        })?;
        let index = usize::try_from(index).map_err(|_| {
            SdkError::Protocol(format!(
                "embeddings response data[{position}] index out of range"
            ))
        })?;
        let raw_embedding = entry
            .get("embedding")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                SdkError::Protocol(format!(
                    "embeddings response data[{position}] missing 'embedding' array"
                ))
            })?;
        let mut embedding = Vec::with_capacity(raw_embedding.len());
        for (component, raw) in raw_embedding.iter().enumerate() {
            let number = raw.as_f64().ok_or_else(|| {
                SdkError::Protocol(format!(
                    "embeddings response data[{position}].embedding[{component}] is not a number"
                ))
            })?;
            #[allow(clippy::cast_possible_truncation)]
            let number = number as f32;
            if !number.is_finite() {
                return Err(SdkError::Protocol(format!(
                    "embeddings response data[{position}].embedding[{component}] is out of range"
                )));
            }
            embedding.push(number);
        }
        data.push(EmbeddingObject {
            object,
            index,
            embedding,
        });
    }
    let usage = match value.get("usage") {
        None | Some(Value::Null) => EmbeddingUsage::default(),
        Some(raw_usage) => {
            if !raw_usage.is_object() {
                return Err(SdkError::Protocol(
                    "embeddings response 'usage' must be an object".to_owned(),
                ));
            }
            EmbeddingUsage {
                prompt_tokens: json_count(raw_usage.get("prompt_tokens")),
                total_tokens: json_count(raw_usage.get("total_tokens")),
            }
        }
    };
    Ok(EmbeddingResponse {
        object,
        data,
        model: model_or(value.get("model"), fallback_model),
        usage,
    })
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use serde_json::{Value, json};

    use super::*;
    use crate::error::SdkError;

    #[derive(Debug)]
    struct CapturedRequest {
        method: String,
        path: String,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl CapturedRequest {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(key, _)| key.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        }

        fn json_body(&self) -> Value {
            serde_json::from_slice(&self.body).unwrap()
        }
    }

    struct MockServer {
        port: u16,
        captured: mpsc::Receiver<CapturedRequest>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockServer {
        fn start(response: Vec<u8>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let (tx, rx) = mpsc::channel();
            let handle = thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                let mut buf = Vec::new();
                let mut tmp = [0_u8; 2048];
                let header_end = loop {
                    let read = stream.read(&mut tmp).unwrap();
                    assert!(read != 0, "client closed before sending headers");
                    buf.extend_from_slice(&tmp[..read]);
                    if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break pos + 4;
                    }
                };
                let head_text = String::from_utf8_lossy(&buf[..header_end - 4]).into_owned();
                let mut lines = head_text.split("\r\n");
                let request_line = lines.next().unwrap_or_default();
                let mut parts = request_line.split_whitespace();
                let method = parts.next().unwrap_or_default().to_owned();
                let path = parts.next().unwrap_or_default().to_owned();
                let mut headers = Vec::new();
                let mut content_length = 0_usize;
                for line in lines {
                    if line.is_empty() {
                        continue;
                    }
                    if let Some((name, value)) = line.split_once(':') {
                        let name = name.trim().to_owned();
                        let value = value.trim().to_owned();
                        if name.eq_ignore_ascii_case("content-length") {
                            content_length = value.parse().unwrap_or(0);
                        }
                        headers.push((name, value));
                    }
                }
                while buf.len() < header_end + content_length {
                    let read = stream.read(&mut tmp).unwrap();
                    if read == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..read]);
                }
                let end = (header_end + content_length).min(buf.len());
                let body = buf[header_end..end].to_vec();
                let _ = tx.send(CapturedRequest {
                    method,
                    path,
                    headers,
                    body,
                });
                stream.write_all(&response).unwrap();
                stream.flush().unwrap();
            });
            Self {
                port,
                captured: rx,
                handle: Some(handle),
            }
        }

        fn base_url(&self) -> String {
            format!("http://127.0.0.1:{}", self.port)
        }

        fn finish(mut self) -> CapturedRequest {
            if let Some(handle) = self.handle.take() {
                handle.join().unwrap();
            }
            self.captured.recv().unwrap()
        }
    }

    fn json_response(status: u16, body: &str) -> Vec<u8> {
        format!(
            "HTTP/1.1 {status} Status\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    #[test]
    fn embeddings_single_request_parses_response_and_options() {
        let reply = r#"{"object":"list","data":[{"object":"embedding","index":0,"embedding":[0.25,-0.5,1.0]}],"model":"embed-model","usage":{"prompt_tokens":3,"total_tokens":3}}"#;
        let server = MockServer::start(json_response(200, reply));
        let mut client = ServerClient::new(server.base_url()).with_api_key("embedding-secret-key");
        let response = client
            .embeddings(
                "hello",
                &EmbeddingOptions {
                    model: Some("embed-model".to_owned()),
                    pooling: Some("mean".to_owned()),
                    normalize: Some(false),
                },
            )
            .unwrap();
        assert_eq!(response.object, "list");
        assert_eq!(response.model, "embed-model");
        assert_eq!(
            response.data,
            vec![EmbeddingObject {
                object: "embedding".to_owned(),
                index: 0,
                embedding: vec![0.25, -0.5, 1.0],
            }]
        );
        assert_eq!(
            response.usage,
            EmbeddingUsage {
                prompt_tokens: 3,
                total_tokens: 3,
            }
        );

        let request = server.finish();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/embeddings");
        assert_eq!(
            request.header("authorization"),
            Some("Bearer embedding-secret-key")
        );
        assert_eq!(request.header("content-type"), Some("application/json"));
        assert_eq!(request.header("accept"), Some("application/json"));
        assert_eq!(
            request.json_body(),
            json!({
                "input": "hello",
                "model": "embed-model",
                "pooling": "mean",
                "normalize": false,
            })
        );
    }

    #[test]
    fn embeddings_batch_uses_default_model_and_tolerates_missing_usage() {
        let reply = r#"{"object":"list","data":[{"object":"embedding","index":0,"embedding":[1.0]},{"object":"embedding","index":1,"embedding":[-2.0]}],"model":"default-embed"}"#;
        let server = MockServer::start(json_response(200, reply));
        let mut client = ServerClient::new(server.base_url()).with_model("default-embed");
        let response = client
            .embeddings(
                vec!["first".to_owned(), "second".to_owned()],
                &EmbeddingOptions::default(),
            )
            .unwrap();
        assert_eq!(response.model, "default-embed");
        assert_eq!(response.data.len(), 2);
        assert_eq!(response.data[0].index, 0);
        assert_eq!(response.data[1].index, 1);
        assert_eq!(response.data[0].embedding, vec![1.0]);
        assert_eq!(response.data[1].embedding, vec![-2.0]);
        assert_eq!(response.usage, EmbeddingUsage::default());

        let request = server.finish();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/embeddings");
        assert_eq!(
            request.json_body(),
            json!({
                "input": ["first", "second"],
                "model": "default-embed",
            })
        );
    }

    #[test]
    fn embeddings_http_error_and_invalid_inputs() {
        let error_body = r#"{"error":{"message":"input at index 0 must not be empty","type":"invalid_request_error"}}"#;
        let server = MockServer::start(json_response(400, error_body));
        let mut client = ServerClient::new(server.base_url());
        let err = client
            .embeddings("hello", &EmbeddingOptions::default())
            .unwrap_err();
        match err {
            SdkError::HttpStatus { status, message } => {
                assert_eq!(status, 400);
                assert!(
                    message.contains("must not be empty"),
                    "message was: {message}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let request = server.finish();
        assert_eq!(request.path, "/v1/embeddings");

        let mut offline = ServerClient::new("http://127.0.0.1:1");
        assert!(matches!(
            offline
                .embeddings("", &EmbeddingOptions::default())
                .unwrap_err(),
            SdkError::InvalidInput(_)
        ));
        assert!(matches!(
            offline
                .embeddings(Vec::<String>::new(), &EmbeddingOptions::default())
                .unwrap_err(),
            SdkError::InvalidInput(_)
        ));
        assert!(matches!(
            offline
                .embeddings(
                    vec!["ok".to_owned(), String::new()],
                    &EmbeddingOptions::default()
                )
                .unwrap_err(),
            SdkError::InvalidInput(_)
        ));
    }

    #[test]
    fn embeddings_malformed_response_is_protocol_error() {
        let reply = r#"{"object":"list","data":[{"object":"embedding","index":0,"embedding":["bad"]}],"model":"m"}"#;
        let server = MockServer::start(json_response(200, reply));
        let mut client = ServerClient::new(server.base_url());
        let err = client
            .embeddings("hello", &EmbeddingOptions::default())
            .unwrap_err();
        assert!(matches!(err, SdkError::Protocol(_)));
        let _ = server.finish();
    }
}
