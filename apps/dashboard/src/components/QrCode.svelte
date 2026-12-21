<script lang="ts">
  import QRCode from "qrcode";

  let {
    value,
    size = 168,
    label = "",
    caption = "",
  }: {
    value: string;
    size?: number;
    label?: string;
    caption?: string;
  } = $props();

  let dataUrl = $state("");
  let error = $state<string | null>(null);

  $effect(() => {
    const current = value;
    let cancelled = false;
    if (!current) {
      dataUrl = "";
      return;
    }
    QRCode.toDataURL(current, { width: size * 2, margin: 1, errorCorrectionLevel: "M" })
      .then((url) => {
        if (!cancelled) {
          dataUrl = url;
          error = null;
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) error = err instanceof Error ? err.message : "QR generation failed";
      });
    return () => {
      cancelled = true;
    };
  });
</script>

<div class="flex flex-col items-center gap-2">
  <div
    class="grid place-items-center overflow-hidden rounded-[var(--radius-widget)] border border-line bg-white p-2"
    style:width={`${size + 16}px`}
    style:height={`${size + 16}px`}
  >
    {#if dataUrl}
      <img src={dataUrl} alt={label || "QR code"} width={size} height={size} class="block" />
    {:else if error}
      <span class="px-2 text-center text-[10px] text-[var(--err)]">{error}</span>
    {:else}
      <span class="text-[10px] text-muted-2">Generating QR…</span>
    {/if}
  </div>
  {#if caption}
    <p class="max-w-[220px] break-all text-center font-mono text-[10px] text-muted-2">{caption}</p>
  {/if}
</div>
