import { isValidHexPubkey } from "$lib/utils";
import {
  KIND_JOB_FEEDBACK,
  KIND_JOB_REQUEST_PARAM,
  KIND_JOB_RESULT_PARAM,
  getNip07,
  parseFeedbackEvent,
  parseResultEvent,
  sharedNostrPoolClient,
  signEventWithNip07,
} from "$services/nostr-client";

export interface DvmChatRequest {
  prompt: string;
  model?: string;
  maxTokens?: number;
  /** Target worker's secp256k1 pubkey (hex) when known; broadcast otherwise. */
  providerPubkey?: string | null;
  relayUrls: string[];
  signal: AbortSignal;
  onToken: (token: string) => void;
  timeoutMs?: number;
}

export interface DvmChatTemplate {
  kind: number;
  created_at: number;
  tags: string[][];
  content: string;
}

/** Build the unsigned kind:5050 request, matching the Rust DVM worker format. */
export function buildDvmRequestTemplate(
  input: Pick<DvmChatRequest, "prompt" | "model" | "maxTokens" | "providerPubkey">,
  createdAtSeconds: number,
): DvmChatTemplate {
  const tags: string[][] = [
    ["i", input.prompt, "text"],
    ["service", "llm-inference"],
    ["bid", "0", "msats"],
    ["output", "text/plain"],
  ];
  if (input.model && input.model !== "default" && input.model !== "dvm-default") {
    tags.push(["param", "model", input.model]);
  }
  if (input.maxTokens && input.maxTokens > 0) {
    tags.push(["param", "max_tokens", String(Math.round(input.maxTokens))]);
  }
  const provider = input.providerPubkey?.trim().toLowerCase();
  if (provider && isValidHexPubkey(provider)) tags.push(["p", provider]);
  return { kind: KIND_JOB_REQUEST_PARAM, created_at: createdAtSeconds, tags, content: "" };
}

/** Emit only the unseen suffix of a cumulative (snapshot) worker payload. */
export function emitSnapshotSuffix(
  emitted: string,
  snapshot: string,
  onToken: (token: string) => void,
): string {
  if (!snapshot) return emitted;
  if (emitted === "") {
    onToken(snapshot);
    return snapshot;
  }
  if (snapshot === emitted) return emitted;
  if (snapshot.startsWith(emitted)) {
    const suffix = snapshot.slice(emitted.length);
    onToken(suffix);
    return snapshot;
  }
  if (emitted.startsWith(snapshot)) return emitted;
  // Unrelated payload (e.g. a fresh delta): append it verbatim.
  onToken(snapshot);
  return emitted + snapshot;
}

async function decryptPayload(
  senderPubkey: string,
  ciphertext: string,
): Promise<string> {
  const signer = getNip07();
  if (!signer?.nip44?.decrypt) {
    throw new Error(
      "Received a NIP-44 encrypted DVM response, but this NIP-07 signer cannot decrypt it.",
    );
  }
  return signer.nip44.decrypt(senderPubkey, ciphertext);
}

/**
 * Send a live kind:5050 DVM job over the configured relays and stream the
 * worker's kind:7000 feedback / kind:6050 result back as chat tokens.
 */
export function runDvmChat(input: DvmChatRequest): Promise<{ requestId: string }> {
  const relayUrls = [...new Set(input.relayUrls.map((u) => u.trim()).filter(Boolean))];
  const timeoutMs = input.timeoutMs ?? 120_000;
  return (async () => {
    if (!getNip07()) {
      throw new Error(
        "NIP-07 signer not available. Connect Alby, nos2x or Amber to send live kind:5050 DVM jobs.",
      );
    }
    if (relayUrls.length === 0) {
      throw new Error(
        "No writable Nostr relays configured. Add a relay in Monitor → Relays first.",
      );
    }
    if (input.signal.aborted) throw new DOMException("Aborted", "AbortError");

    const signed = await signEventWithNip07(
      buildDvmRequestTemplate(input, Math.floor(Date.now() / 1000)),
    );
    const requestId = signed.id;

    return await new Promise<{ requestId: string }>((resolve, reject) => {
      let settled = false;
      let emitted = "";
      let unsubscribe: (() => void) | null = null;

      const cleanup = () => {
        clearTimeout(timer);
        input.signal.removeEventListener("abort", onAbort);
        unsubscribe?.();
      };
      const finish = (error?: Error) => {
        if (settled) return;
        settled = true;
        cleanup();
        if (error) reject(error);
        else resolve({ requestId });
      };
      const onAbort = () => finish(new DOMException("Aborted", "AbortError"));
      const timer = setTimeout(
        () =>
          finish(
            new Error(
              "No DVM worker responded within " +
                `${Math.round(timeoutMs / 1000)}s. Is a bitos-ai DVM worker subscribed to these relays?`,
            ),
          ),
        timeoutMs,
      );
      input.signal.addEventListener("abort", onAbort, { once: true });

      unsubscribe = sharedNostrPoolClient.subscribe(
        [
          {
            kinds: [KIND_JOB_FEEDBACK, KIND_JOB_RESULT_PARAM],
            "#e": [requestId],
            "#p": [signed.pubkey],
          },
        ],
        {
          relays: relayUrls,
          onEvent: (event) => {
            void (async () => {
              try {
                if (event.kind === KIND_JOB_FEEDBACK) {
                  const feedback = parseFeedbackEvent(event);
                  if (!feedback) return;
                  if (feedback.status === "failed") {
                    finish(
                      new Error(
                        feedback.message && feedback.message !== "failed"
                          ? feedback.message
                          : "DVM worker reported an error.",
                      ),
                    );
                    return;
                  }
                  if (feedback.encrypted) {
                    const plain = await decryptPayload(event.pubkey, event.content);
                    emitted = emitSnapshotSuffix(emitted, plain, input.onToken);
                  } else if (feedback.content) {
                    emitted = emitSnapshotSuffix(emitted, feedback.content, input.onToken);
                  }
                  return;
                }
                const result = parseResultEvent(event);
                if (!result) return;
                const output = result.encrypted
                  ? await decryptPayload(event.pubkey, event.content)
                  : result.output;
                emitted = emitSnapshotSuffix(emitted, output, input.onToken);
                finish();
              } catch (error) {
                finish(error instanceof Error ? error : new Error("DVM response failed"));
              }
            })();
          },
        },
      );

      void sharedNostrPoolClient.publish(relayUrls, signed).catch((error: unknown) => {
        finish(
          error instanceof Error
            ? new Error(`Could not publish kind:5050 request: ${error.message}`)
            : new Error("Could not publish kind:5050 request to any relay."),
        );
      });
    });
  })();
}
