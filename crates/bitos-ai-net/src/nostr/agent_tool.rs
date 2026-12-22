//! Sandboxed Nostr note publish/query tool (T-11.3).

use bitos_ai_infer::agent::sandbox::{SandboxPolicy, ToolPermission};
use bitos_ai_infer::agent::tools::AgentTool;
use bitos_ai_infer::structured::{JsonSchema, ToolDefinition};
use bitos_ai_infer::{InferError, InferResult};
use serde_json::{Map, Value, json};

use crate::nostr::event::{NostrEvent, NostrFilter};
use crate::nostr::keys::NostrKeypair;
use crate::nostr::relay_pool::{RelayPool, RelayTransport};

/// Default maximum number of notes returned by a `query` action.
const DEFAULT_QUERY_LIMIT: usize = 10;
/// Inclusive upper bound for a `query` action's `limit` parameter.
const MAX_QUERY_LIMIT: u64 = 50;

/// Sandboxed Nostr note publish/query tool (`name = "nostr"`).
pub struct NostrTool<T: RelayTransport> {
    keys: NostrKeypair,
    pool: RelayPool<T>,
}

impl<T: RelayTransport> NostrTool<T> {
    /// Create a new [`NostrTool`] signing events with `keys` and using `pool`.
    #[must_use]
    pub const fn new(keys: NostrKeypair, pool: RelayPool<T>) -> Self {
        Self { keys, pool }
    }

    fn publish(&self, arguments: &Map<String, Value>) -> InferResult<String> {
        let content = arguments
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                InferError::Agent("nostr publish action requires a string `content`".to_owned())
            })?;
        if content.is_empty() {
            return Err(InferError::Agent(
                "nostr publish action requires non-empty `content`".to_owned(),
            ));
        }
        let tags = parse_tags(arguments.get("tags"))?;
        let event = NostrEvent::new_signed(&self.keys, 1, tags, content)
            .map_err(|err| InferError::Agent(format!("nostr event signing failed: {err}")))?;
        self.pool
            .publish(event.clone())
            .map_err(|err| InferError::Agent(format!("nostr publish failed: {err}")))?;
        let payload = json!({
            "event_id": event.id,
            "kind": event.kind,
            "pubkey": event.pubkey,
        });
        serde_json::to_string(&payload).map_err(|err| {
            InferError::Agent(format!(
                "nostr publish response serialization failed: {err}"
            ))
        })
    }

    fn query(
        &self,
        arguments: &Map<String, Value>,
        sandbox: &SandboxPolicy,
    ) -> InferResult<String> {
        let limit = parse_limit(arguments.get("limit"))?;
        let filter = NostrFilter {
            kinds: Some(vec![1]),
            limit: Some(limit),
            ..NostrFilter::default()
        };
        let events = self
            .pool
            .poll_unique(&filter)
            .map_err(|err| InferError::Agent(format!("nostr query failed: {err}")))?;
        let notes: Vec<Value> = events
            .into_iter()
            .map(|event| {
                json!({
                    "id": event.id,
                    "pubkey": event.pubkey,
                    "created_at": event.created_at,
                    "content": event.content,
                })
            })
            .collect();
        let serialized = serde_json::to_string(&notes).map_err(|err| {
            InferError::Agent(format!("nostr query response serialization failed: {err}"))
        })?;
        Ok(sandbox.clip_output(&serialized))
    }
}

impl<T: RelayTransport> AgentTool for NostrTool<T> {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "nostr".to_owned(),
            description: "Publish or query kind-1 Nostr notes through the relay pool.".to_owned(),
            parameters: JsonSchema::Object {
                properties: vec![
                    (
                        "action".to_owned(),
                        JsonSchema::string_enum(["publish", "query"]),
                    ),
                    ("content".to_owned(), JsonSchema::string()),
                    (
                        "tags".to_owned(),
                        JsonSchema::Array {
                            items: Box::new(JsonSchema::string()),
                        },
                    ),
                    ("limit".to_owned(), JsonSchema::Integer),
                ],
                required: vec!["action".to_owned()],
            },
        }
    }

    fn permission(&self, _arguments: &Value) -> ToolPermission {
        ToolPermission::Nostr
    }

    fn execute(&self, arguments: &Value, sandbox: &SandboxPolicy) -> InferResult<String> {
        sandbox.authorize_tool(ToolPermission::Nostr)?;
        let object = arguments.as_object().ok_or_else(|| {
            InferError::Agent("nostr tool arguments must be a JSON object".to_owned())
        })?;
        let action = object
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| InferError::Agent("nostr tool requires a string `action`".to_owned()))?;
        match action {
            "publish" => self.publish(object),
            "query" => self.query(object, sandbox),
            other => Err(InferError::Agent(format!(
                "unknown nostr tool action `{other}`"
            ))),
        }
    }
}

fn parse_tags(value: Option<&Value>) -> InferResult<Vec<Vec<String>>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let items = value.as_array().ok_or_else(|| {
        InferError::Agent("nostr tool `tags` must be an array of strings".to_owned())
    })?;
    let mut tags = Vec::with_capacity(items.len());
    for item in items {
        let raw = item.as_str().ok_or_else(|| {
            InferError::Agent("nostr tool `tags` entries must be strings".to_owned())
        })?;
        if raw.is_empty() || raw.contains('\0') {
            return Err(InferError::Agent(
                "nostr tool `tags` entries must be non-empty and contain no NUL".to_owned(),
            ));
        }
        let tag = match raw.split_once(':') {
            Some((key, value)) => vec![key.to_owned(), value.to_owned()],
            None => vec![raw.to_owned()],
        };
        tags.push(tag);
    }
    Ok(tags)
}

fn parse_limit(value: Option<&Value>) -> InferResult<usize> {
    let Some(value) = value else {
        return Ok(DEFAULT_QUERY_LIMIT);
    };
    if value.is_null() {
        return Ok(DEFAULT_QUERY_LIMIT);
    }
    let limit = value.as_u64().ok_or_else(|| {
        InferError::Agent("nostr tool `limit` must be a positive integer".to_owned())
    })?;
    if limit == 0 || limit > MAX_QUERY_LIMIT {
        return Err(InferError::Agent(format!(
            "nostr tool `limit` must be between 1 and {MAX_QUERY_LIMIT}, got {limit}"
        )));
    }
    usize::try_from(limit)
        .map_err(|err| InferError::Agent(format!("nostr tool `limit` is invalid: {err}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::nostr::relay_pool::InMemoryRelayBus;

    fn test_sandbox() -> SandboxPolicy {
        SandboxPolicy::new(std::env::temp_dir())
            .unwrap()
            .allow_nostr()
    }

    fn relay_urls() -> Vec<String> {
        vec!["wss://relay.bitos.local".to_owned()]
    }

    #[test]
    fn nostr_tool_publishes_then_queries_notes() {
        let bus = InMemoryRelayBus::new();
        let relays = relay_urls();
        let keys = NostrKeypair::generate_seeded(801);

        let publish_tool = NostrTool::new(
            keys.clone(),
            RelayPool::new(relays.clone(), bus.clone()).unwrap(),
        );
        let definition = publish_tool.definition();
        assert_eq!(definition.name, "nostr");
        assert_eq!(
            publish_tool.permission(&json!({"action": "publish"})),
            ToolPermission::Nostr
        );

        let sandbox = test_sandbox();
        let published = publish_tool
            .execute(
                &json!({
                    "action": "publish",
                    "content": "hello bits",
                    "tags": ["t:bitos", "misc"]
                }),
                &sandbox,
            )
            .unwrap();
        let published_json: Value = serde_json::from_str(&published).unwrap();
        assert!(
            published_json["event_id"]
                .as_str()
                .is_some_and(|id| !id.is_empty())
        );
        assert_eq!(published_json["kind"], 1);
        assert_eq!(published_json["pubkey"], keys.pubkey_hex());

        let query_tool = NostrTool::new(keys, RelayPool::new(relays, bus).unwrap());
        let queried = query_tool
            .execute(&json!({"action": "query", "limit": 5}), &sandbox)
            .unwrap();
        let notes: Vec<Value> = serde_json::from_str(&queried).unwrap();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0]["content"], "hello bits");
        assert!(notes[0]["id"].as_str().is_some_and(|id| !id.is_empty()));
        assert!(notes[0]["pubkey"].as_str().is_some_and(|pk| !pk.is_empty()));
        assert!(notes[0]["created_at"].as_u64().is_some());
    }

    #[test]
    fn nostr_tool_clips_large_query_output() {
        let bus = InMemoryRelayBus::new();
        let relays = relay_urls();
        let keys = NostrKeypair::generate_seeded(803);
        let publish_tool = NostrTool::new(
            keys.clone(),
            RelayPool::new(relays.clone(), bus.clone()).unwrap(),
        );
        let sandbox = test_sandbox();
        publish_tool
            .execute(
                &json!({"action": "publish", "content": "a long note for clipping"}),
                &sandbox,
            )
            .unwrap();

        let query_tool = NostrTool::new(keys, RelayPool::new(relays, bus).unwrap());
        let mut clipped_sandbox = test_sandbox();
        clipped_sandbox.max_output_bytes = 32;
        let output = query_tool
            .execute(&json!({"action": "query"}), &clipped_sandbox)
            .unwrap();
        assert!(output.contains("truncated"));
    }

    #[test]
    fn nostr_tool_validates_arguments_and_sandbox_permission() {
        let bus = InMemoryRelayBus::new();
        let relays = relay_urls();
        let keys = NostrKeypair::generate_seeded(802);
        let tool = NostrTool::new(keys, RelayPool::new(relays, bus).unwrap());
        let sandbox = test_sandbox();

        // Query limit bounds and default.
        assert!(
            tool.execute(&json!({"action": "query"}), &sandbox)
                .unwrap()
                .starts_with('[')
        );
        assert!(
            tool.execute(&json!({"action": "query", "limit": 0}), &sandbox)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "query", "limit": 51}), &sandbox)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "query", "limit": 50}), &sandbox)
                .is_ok()
        );

        // Unknown action and missing/empty publish content.
        assert!(
            tool.execute(&json!({"action": "delete"}), &sandbox)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "publish"}), &sandbox)
                .is_err()
        );
        assert!(
            tool.execute(&json!({"action": "publish", "content": ""}), &sandbox)
                .is_err()
        );

        // Tag validation.
        assert!(
            tool.execute(
                &json!({"action": "publish", "content": "x", "tags": [""]}),
                &sandbox
            )
            .is_err()
        );
        assert!(
            tool.execute(
                &json!({"action": "publish", "content": "x", "tags": ["a\u{0}b"]}),
                &sandbox
            )
            .is_err()
        );

        // Sandbox must explicitly allow Nostr.
        let denied = SandboxPolicy::default();
        let err = tool
            .execute(&json!({"action": "publish", "content": "blocked"}), &denied)
            .unwrap_err();
        assert!(err.to_string().contains("sandbox"));
    }
}
