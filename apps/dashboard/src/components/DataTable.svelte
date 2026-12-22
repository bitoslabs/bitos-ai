<script lang="ts" generics="T extends Record<string, any>">
  import { ArrowDown, ArrowUp, ArrowUpDown, Search } from "@lucide/svelte";
  import type { Snippet } from "svelte";
  import { untrack } from "svelte";
  import { cn } from "$lib/utils";

  let {
    columns,
    rows,
    rowKey = (row: T) => String(row.id ?? JSON.stringify(row)),
    searchable = false,
    searchPlaceholder = "Search…",
    searchText,
    emptyTitle = "Nothing here yet",
    emptyDescription = "",
    onRowClick,
    rowClass,
    cell,
    toolbar,
    initialSortKey = null,
    initialSortDir = "desc",
    maxHeight = "",
    class: className = "",
  }: {
    columns: Array<{
      key: string;
      label: string;
      sortable?: boolean;
      align?: "left" | "right" | "center";
      width?: string;
      value?: (row: T) => string | number;
    }>;
    rows: T[];
    rowKey?: (row: T) => string;
    searchable?: boolean;
    searchPlaceholder?: string;
    searchText?: (row: T) => string;
    emptyTitle?: string;
    emptyDescription?: string;
    onRowClick?: (row: T) => void;
    rowClass?: (row: T) => string;
    cell?: Snippet<[T, (typeof columns)[number]]>;
    toolbar?: Snippet;
    initialSortKey?: string | null;
    initialSortDir?: "asc" | "desc";
    maxHeight?: string;
    class?: string;
  } = $props();

  let query = $state("");
  let sortKey = $state<string | null>(untrack(() => initialSortKey));
  let sortDir = $state<"asc" | "desc">(untrack(() => initialSortDir));

  function rawValue(row: T, col: (typeof columns)[number]): string | number {
    if (col.value) return col.value(row);
    const v = row[col.key];
    if (v === null || v === undefined) return "";
    if (typeof v === "number" || typeof v === "string") return v;
    return JSON.stringify(v);
  }

  const filtered = $derived.by(() => {
    let list = rows;
    const q = query.trim().toLowerCase();
    if (searchable && q) {
      list = list.filter((row) => {
        const haystack = searchText
          ? searchText(row)
          : columns.map((c) => String(rawValue(row, c))).join(" ");
        return haystack.toLowerCase().includes(q);
      });
    }
    if (sortKey) {
      const col = columns.find((c) => c.key === sortKey);
      if (col) {
        const dir = sortDir === "asc" ? 1 : -1;
        list = [...list].sort((a, b) => {
          const av = rawValue(a, col);
          const bv = rawValue(b, col);
          if (typeof av === "number" && typeof bv === "number") return (av - bv) * dir;
          return String(av).localeCompare(String(bv)) * dir;
        });
      }
    }
    return list;
  });

  function toggleSort(col: (typeof columns)[number]): void {
    if (!col.sortable) return;
    if (sortKey === col.key) {
      sortDir = sortDir === "asc" ? "desc" : "asc";
    } else {
      sortKey = col.key;
      sortDir = "desc";
    }
  }
</script>

<div class={cn("flex min-w-0 flex-col", className)}>
  {#if searchable || toolbar}
    <div class="mb-3 flex flex-wrap items-center gap-2">
      {#if searchable}
        <div class="relative min-w-[180px] max-w-xs flex-1">
          <Search class="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-muted-2" />
          <input
            class="input !pl-8"
            placeholder={searchPlaceholder}
            bind:value={query}
            aria-label={searchPlaceholder}
          />
        </div>
      {/if}
      {@render toolbar?.()}
    </div>
  {/if}

  <div class="overflow-auto rounded-[var(--radius-widget)] border border-line" style:max-height={maxHeight}>
    <table class="w-full border-collapse text-left text-xs">
      <thead class="sticky top-0 z-10 bg-[var(--panel-strong)]">
        <tr class="border-b border-line">
          {#each columns as col (col.key)}
            <th
              scope="col"
              class={cn(
                "px-3 py-2 text-[10px] font-semibold uppercase tracking-wider text-muted-2",
                col.align === "right" && "text-right",
                col.align === "center" && "text-center",
                col.sortable && "cursor-pointer select-none hover:text-fg",
              )}
              style:width={col.width}
            >
              {#if col.sortable}
                <button
                  type="button"
                  class="inline-flex items-center gap-1 uppercase tracking-wider"
                  onclick={() => toggleSort(col)}
                  aria-label={`Sort by ${col.label}`}
                >
                  {col.label}
                  {#if sortKey === col.key}
                    {#if sortDir === "asc"}
                      <ArrowUp class="size-3" />
                    {:else}
                      <ArrowDown class="size-3" />
                    {/if}
                  {:else}
                    <ArrowUpDown class="size-3 opacity-40" />
                  {/if}
                </button>
              {:else}
                {col.label}
              {/if}
            </th>
          {/each}
        </tr>
      </thead>
      <tbody>
        {#if filtered.length === 0}
          <tr>
            <td colspan={columns.length} class="px-4 py-10 text-center">
              <div class="font-display text-sm font-semibold text-fg">{emptyTitle}</div>
              {#if emptyDescription}
                <p class="mt-1 text-xs text-muted">{emptyDescription}</p>
              {/if}
            </td>
          </tr>
        {:else}
          {#each filtered as row (rowKey(row))}
            <tr
              class={cn(
                "border-b border-line/60 last:border-0 transition-colors",
                onRowClick && "cursor-pointer hover:bg-surface-2",
                rowClass?.(row),
              )}
              onclick={() => onRowClick?.(row)}
            >
              {#each columns as col (col.key)}
                <td
                  class={cn(
                    "px-3 py-2.5 align-middle text-toned",
                    col.align === "right" && "text-right",
                    col.align === "center" && "text-center",
                  )}
                >
                  {#if cell}
                    {@render cell(row, col)}
                  {:else}
                    {rawValue(row, col)}
                  {/if}
                </td>
              {/each}
            </tr>
          {/each}
        {/if}
      </tbody>
    </table>
  </div>
  {#if searchable && filtered.length !== rows.length}
    <p class="mt-2 text-[11px] text-muted-2">Showing {filtered.length} of {rows.length}</p>
  {/if}
</div>
