import type { HubItem } from "$lib/types";
import { copyText } from "$lib/utils";
import { ApiError } from "$services/api-client";
import { auth } from "$state/auth.svelte";
import { ui } from "$state/ui.svelte";
import { hubPullCommand } from "./hub-helpers";

export async function copyHubPullCommand(item: HubItem): Promise<boolean> {
  const command = hubPullCommand(item);
  const ok = await copyText(command);
  if (!ok) {
    ui.toast("Copy failed", { tone: "error", dedupeKey: "hub-copy-failed" });
    return false;
  }
  ui.toast("CLI pull command copied", {
    tone: "success",
    description: command,
    dedupeKey: `hub-copy-${item.id}`,
  });
  return true;
}

export interface PullResult {
  ok: boolean;
  reason?: "owner" | "auth" | "error";
  message: string;
}

/** Owner-gated pull to the connected node via /v1/admin/models/load. */
export async function pullHubItem(item: HubItem): Promise<PullResult> {
  if (!auth.permissions.canManageNode) {
    ui.toast("Owner key required", {
      tone: "warning",
      description:
        "Connect an owner/admin API key in Settings to pull artifacts directly to the connected node.",
      dedupeKey: "hub-owner-required",
    });
    return { ok: false, reason: "owner", message: "owner key required" };
  }
  try {
    await auth.api.adminLoadModel({
      model: item.id,
      sha256: item.sha256,
      type: item.type,
      source: "hub",
      mirrors: item.mirrors,
    });
    ui.toast("Pull queued", {
      tone: "success",
      description: `${item.name} requested on the connected node (${item.type}).`,
      dedupeKey: `hub-pull-${item.id}`,
    });
    return { ok: true, message: "queued" };
  } catch (error) {
    const status = error instanceof ApiError ? error.status : undefined;
    const message = error instanceof Error ? error.message : "Unknown error";
    if (status === 401 || status === 403) {
      ui.toast("Owner key rejected", {
        tone: "error",
        description: "The connected endpoint rejected the admin API key. Update it in Settings.",
        dedupeKey: "hub-owner-rejected",
      });
      return { ok: false, reason: "auth", message };
    }
    ui.toast("Pull not queued", {
      tone: "warning",
      description: message,
      dedupeKey: `hub-pull-err-${item.id}`,
    });
    return { ok: false, reason: "error", message };
  }
}
