<script lang="ts">
  import type { ServiceType } from "$lib/types";
  import {
    serviceParamSpecs,
    type ServiceParamMap,
  } from "./service-params";

  let {
    service,
    value = $bindable<ServiceParamMap>({}),
  }: {
    service: ServiceType;
    value?: ServiceParamMap;
  } = $props();

  const specs = $derived(serviceParamSpecs(service));
  const current = $derived(value ?? {});
  const fields = $derived(
    specs.map((spec) => ({ ...spec, currentValue: String(current[spec.key] ?? "") })),
  );

  function setValue(key: string, next: string): void {
    value = { ...(value ?? {}), [key]: next };
  }
</script>

{#if specs.length > 0}
  <fieldset
    class="space-y-3 rounded-[var(--radius-widget-sm)] border border-line bg-surface p-3"
    aria-label="Service-specific parameters"
  >
    <legend class="px-1 text-[11px] font-semibold text-fg">Service parameters</legend>
    {#each fields as spec (spec.key)}
      <label class="block">
        <span class="mb-1 flex items-center justify-between gap-2 text-[11px] font-medium text-muted">
          <span>{spec.label}</span>
          {#if spec.optional}
            <span class="text-[10px] text-muted-2">optional</span>
          {/if}
        </span>
        {#if spec.kind === "select"}
          <select
            class="input"
            aria-label={`${service} ${spec.key}`}
            value={spec.currentValue}
            onchange={(event) => setValue(spec.key, event.currentTarget.value)}
          >
            {#if spec.optional && !spec.currentValue}
              <option value="">default</option>
            {/if}
            {#each spec.options ?? [] as option (option.value)}
              <option value={option.value}>{option.label}</option>
            {/each}
          </select>
        {:else if spec.kind === "toggle"}
          <span class="flex items-center gap-2 rounded-[var(--radius-control)] border border-line bg-panel px-2.5 py-1.5">
            <input
              type="checkbox"
              class="size-3.5 accent-[var(--accent)]"
              aria-label={`${service} ${spec.key}`}
              checked={spec.currentValue === "true"}
              onchange={(event) => setValue(spec.key, event.currentTarget.checked ? "true" : "false")}
            />
            <span class="text-[11px] text-toned">{spec.currentValue === "true" ? "true" : "false"}</span>
          </span>
        {:else if spec.kind === "textarea"}
          <textarea
            class="input min-h-[64px] resize-y text-xs"
            rows="2"
            placeholder={spec.placeholder ?? ""}
            aria-label={`${service} ${spec.key}`}
            value={spec.currentValue}
            oninput={(event) => setValue(spec.key, event.currentTarget.value)}
          ></textarea>
        {:else}
          <input
            class="input"
            type={spec.kind === "number" ? "number" : "text"}
            min={spec.kind === "number" ? spec.min : undefined}
            max={spec.kind === "number" ? spec.max : undefined}
            step={spec.kind === "number" ? 1 : undefined}
            placeholder={spec.placeholder ?? ""}
            aria-label={`${service} ${spec.key}`}
            value={spec.currentValue}
            oninput={(event) => setValue(spec.key, event.currentTarget.value)}
          />
        {/if}
        {#if spec.help}
          <span class="mt-1 block text-[10.5px] text-muted-2">{spec.help}</span>
        {/if}
      </label>
    {/each}
  </fieldset>
{/if}
