import {
  Activity,
  Award,
  Cpu,
  Inbox,
  ListChecks,
  MessageSquare,
  Package,
  Radio,
  Rocket,
  Server,
  Settings,
  Store,
  Wallet,
} from "@lucide/svelte";
import type { Component } from "svelte";

export const NAV_ICONS: Record<string, Component<any>> = {
  store: Store,
  "message-square": MessageSquare,
  "list-checks": ListChecks,
  package: Package,
  server: Server,
  inbox: Inbox,
  rocket: Rocket,
  award: Award,
  cpu: Cpu,
  settings: Settings,
  activity: Activity,
  radio: Radio,
  wallet: Wallet,
};

export function navIcon(name: string): Component<any> {
  return NAV_ICONS[name] ?? Store;
}
