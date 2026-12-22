(function (App) {
  "use strict";

  const t = van.tags;

  function codeBlock(lang, code) {
    return t.div(
      { class: "code-block" },
      t.div(
        { class: "code-head" },
        t.span({}, lang || "text"),
        t.button(
          { class: "code-copy", type: "button", "data-code": encodeURIComponent(code) },
          "Copy"
        )
      ),
      t.pre({}, t.code({}, code))
    );
  }

  function renderInline(input) {
    const text = String(input == null ? "" : input);
    const out = [];
    let buffer = "";

    function flush() {
      if (buffer) {
        out.push(buffer);
        buffer = "";
      }
    }

    let i = 0;
    while (i < text.length) {
      const ch = text[i];

      if (ch === "`") {
        const end = text.indexOf("`", i + 1);
        if (end > i + 1) {
          flush();
          out.push(t.code({ class: "inline" }, text.slice(i + 1, end)));
          i = end + 1;
          continue;
        }
      }

      if (ch === "[") {
        const closeLabel = text.indexOf("](", i + 1);
        if (closeLabel !== -1) {
          const closeUrl = text.indexOf(")", closeLabel + 2);
          if (closeUrl !== -1) {
            const label = text.slice(i + 1, closeLabel);
            const url = text.slice(closeLabel + 2, closeUrl);
            if (label && url && !/\s/.test(url) && /^(https?:|mailto:)/i.test(url)) {
              flush();
              out.push(
                t.a(
                  { href: url, target: "_blank", rel: "noopener noreferrer" },
                  ...renderInline(label)
                )
              );
              i = closeUrl + 1;
              continue;
            }
          }
        }
      }

      if (ch === "*" && text[i + 1] === "*") {
        const end = text.indexOf("**", i + 2);
        if (end > i + 2) {
          flush();
          out.push(t.strong({}, ...renderInline(text.slice(i + 2, end))));
          i = end + 2;
          continue;
        }
      }

      if (ch === "~" && text[i + 1] === "~") {
        const end = text.indexOf("~~", i + 2);
        if (end > i + 2) {
          flush();
          out.push(t.del({}, ...renderInline(text.slice(i + 2, end))));
          i = end + 2;
          continue;
        }
      }

      if (ch === "*" && text[i + 1] !== "*" && (i === 0 || text[i - 1] !== "*")) {
        let end = -1;
        for (let j = i + 1; j < text.length && text[j] !== "\n"; j++) {
          if (text[j] === "*") {
            end = j;
            break;
          }
        }
        if (end > i + 1) {
          flush();
          out.push(t.em({}, ...renderInline(text.slice(i + 1, end))));
          i = end + 1;
          continue;
        }
      }

      buffer += ch;
      i++;
    }

    flush();
    return out;
  }

  function splitRow(line) {
    return line
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => cell.trim());
  }

  function alignProps(align) {
    if (/^:-+:$/.test(align || "")) return { class: "align-center" };
    if (/-+:$/.test(align || "")) return { class: "align-right" };
    return {};
  }

  function tableNode(header, aligns, rows) {
    const head = t.thead(
      {},
      t.tr(
        {},
        ...header.map((cell, idx) => t.th(alignProps(aligns[idx]), ...renderInline(cell)))
      )
    );
    const body = t.tbody(
      {},
      ...rows.map((row) =>
        t.tr(
          {},
          ...header.map((_, idx) => t.td(alignProps(aligns[idx]), ...renderInline(row[idx] || "")))
        )
      )
    );
    return t.div({ class: "table-wrap" }, t.table({}, head, body));
  }

  function renderMarkdown(source) {
    const blocks = [];
    let text = String(source == null ? "" : source);
    text = text.replace(/```([^\n`]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const idx = blocks.length;
      blocks.push(codeBlock(lang.trim(), code.replace(/\n$/, "")));
      return `\u0000CB${idx}\u0000`;
    });

    const lines = text.split("\n");
    const out = [];
    let i = 0;

    const blockStart = (line) =>
      /^\s*#{1,6}\s/.test(line) ||
      /^\s*>/.test(line) ||
      /^\s*([-*+])\s+/.test(line) ||
      /^\s*\d+\.\s+/.test(line) ||
      /^\s*(-{3,}|\*{3,})\s*$/.test(line) ||
      /^\s*\u0000CB\d+\u0000\s*$/.test(line);
    const tableStart = (line, next) =>
      line.indexOf("|") !== -1 && !!next && /^\s*\|?\s*:?-{2,}/.test(next);

    while (i < lines.length) {
      const line = lines[i];
      if (/^\s*$/.test(line)) {
        i++;
        continue;
      }

      const fence = line.match(/^\s*\u0000CB(\d+)\u0000\s*$/);
      if (fence) {
        out.push(blocks[Number(fence[1])]);
        i++;
        continue;
      }

      const head = line.match(/^\s*(#{1,6})\s+(.*)$/);
      if (head) {
        const level = Math.min(head[1].length, 3);
        out.push(t["h" + level]({}, ...renderInline(head[2])));
        i++;
        continue;
      }

      if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) {
        out.push(t.hr());
        i++;
        continue;
      }

      if (/^\s*>/.test(line)) {
        const quote = [];
        while (i < lines.length && /^\s*>/.test(lines[i])) {
          quote.push(lines[i].replace(/^\s*>\s?/, ""));
          i++;
        }
        const children = [];
        quote.forEach((q, idx) => {
          if (idx) children.push(t.br());
          children.push(...renderInline(q));
        });
        out.push(t.blockquote({}, ...children));
        continue;
      }

      if (tableStart(line, lines[i + 1])) {
        const header = splitRow(line);
        const aligns = splitRow(lines[i + 1]);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].indexOf("|") !== -1 && !/^\s*$/.test(lines[i])) {
          rows.push(splitRow(lines[i]));
          i++;
        }
        out.push(tableNode(header, aligns, rows));
        continue;
      }

      const ul = line.match(/^\s*([-*+])\s+/);
      const ol = line.match(/^\s*\d+\.\s+/);
      if (ul || ol) {
        const ordered = Boolean(ol);
        const items = [];
        while (i < lines.length) {
          const match = lines[i].match(ordered ? /^\s*\d+\.\s+(.*)$/ : /^\s*[-*+]\s+(.*)$/);
          if (!match) break;
          items.push(t.li({}, ...renderInline(match[1])));
          i++;
        }
        out.push(ordered ? t.ol({}, ...items) : t.ul({}, ...items));
        continue;
      }

      const para = [line];
      i++;
      while (
        i < lines.length &&
        !/^\s*$/.test(lines[i]) &&
        !blockStart(lines[i]) &&
        !tableStart(lines[i], lines[i + 1])
      ) {
        para.push(lines[i]);
        i++;
      }
      const paraChildren = [];
      para.forEach((part, idx) => {
        if (idx) paraChildren.push(t.br());
        paraChildren.push(...renderInline(part));
      });
      out.push(t.p({}, ...paraChildren));
    }

    return out;
  }

  App.markdown = { renderMarkdown };
})(globalThis.BitosUI = globalThis.BitosUI || {});
