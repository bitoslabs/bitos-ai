(function (App) {
  "use strict";

  const S = van.tags("http://www.w3.org/2000/svg");

  function base(size, attrs, children) {
    const merged = Object.assign(
      {
        width: size,
        height: size,
        viewBox: "0 0 24 24",
        fill: "none",
        stroke: "currentColor",
        "stroke-width": 2,
        "aria-hidden": "true"
      },
      attrs || {}
    );
    return S.svg(merged, ...children);
  }

  function logo(size, radius, strokeWidth) {
    return base(
      size,
      { "stroke-width": strokeWidth, "stroke-linejoin": "round" },
      [
        S.polygon({ points: "12 2 21 7 21 17 12 22 3 17 3 7 12 2" }),
        S.circle({ cx: 12, cy: 12, r: radius })
      ]
    );
  }

  const icons = {
    logo: (size = 18) => logo(size, 3.1, 1.9),
    heroLogo: (size = 28) => logo(size, 3.2, 1.8),
    avatarLogo: (size = 15) => logo(size, 2.6, 2),

    plus: (size = 15, attrs) =>
      base(size, attrs, [S.path({ d: "M12 5v14M5 12h14" })]),

    search: (size = 13, attrs) =>
      base(size, attrs, [
        S.circle({ cx: 11, cy: 11, r: 8 }),
        S.path({ d: "m21 21-4.3-4.3" })
      ]),

    chevronRight: (size = 13, attrs) =>
      base(size, attrs, [S.path({ d: "m9 18 6-6-6-6" })]),

    chevronDown: (size = 14, attrs) =>
      base(size, attrs, [S.path({ d: "m6 9 6 6 6-6" })]),

    sidebar: (size = 17, attrs) =>
      base(size, attrs, [
        S.rect({ width: 18, height: 18, x: 3, y: 3, rx: 2 }),
        S.path({ d: "M9 3v18" })
      ]),

    key: (size = 16, attrs) =>
      base(size, attrs, [
        S.circle({ cx: 7.5, cy: 15.5, r: 4.5 }),
        S.path({ d: "m21 2-9.6 9.6" }),
        S.path({ d: "m15.5 7.5 3 3L22 7l-3-3" })
      ]),

    download: (size = 16, attrs) =>
      base(size, attrs, [
        S.path({ d: "M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" }),
        S.polyline({ points: "7 10 12 15 17 10" }),
        S.line({ x1: 12, x2: 12, y1: 15, y2: 3 })
      ]),

    trash: (size = 16, attrs) =>
      base(size, attrs, [
        S.path({ d: "M3 6h18" }),
        S.path({ d: "M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6" }),
        S.path({ d: "M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2" })
      ]),

    sun: (size = 16, attrs) =>
      base(size, attrs, [
        S.circle({ cx: 12, cy: 12, r: 3 }),
        S.path({
          d:
            "M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"
        })
      ]),

    moon: (size = 16, attrs) =>
      base(size, attrs, [
        S.path({ d: "M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z" })
      ]),

    panelRight: (size = 17, attrs) =>
      base(size, attrs, [
        S.rect({ width: 18, height: 18, x: 3, y: 3, rx: 2 }),
        S.path({ d: "M15 3v18" })
      ]),

    sliders: (size = 14, attrs) =>
      base(size, attrs, [
        S.path({
          d: "M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"
        })
      ]),

    pencil: (size = 14, attrs) =>
      base(size, attrs, [
        S.path({ d: "M12 20h9" }),
        S.path({ d: "M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z" })
      ]),

    send: (size = 16, attrs) =>
      base(size, { "stroke-width": 2.2, "stroke-linejoin": "round", ...(attrs || {}) }, [
        S.path({ d: "m22 2-7 20-4-9-9-4Z" }),
        S.path({ d: "M22 2 11 13" })
      ]),

    stop: (size = 12, attrs) =>
      base(size, { fill: "currentColor", stroke: "none", ...(attrs || {}) }, [
        S.rect({ x: 6, y: 6, width: 12, height: 12, rx: 2 })
      ]),

    close: (size = 16, attrs) =>
      base(size, attrs, [S.path({ d: "M18 6 6 18M6 6l12 12" })]),

    pin: (size = 12, attrs) =>
      base(size, attrs, [
        S.path({ d: "M12 17v5" }),
        S.path({
          d:
            "M9 10.8a2 2 0 0 1-1.1 1.8l-1.8.9A2 2 0 0 0 5 15.2V16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-.8a2 2 0 0 0-1.1-1.7l-1.8-.9A2 2 0 0 1 15 10.8V7a1 1 0 0 1 1-1 2 2 0 0 0 0-4H8a2 2 0 0 0 0 4 1 1 0 0 1 1 1z"
        })
      ]),

    chat: (size = 12, attrs) =>
      base(size, attrs, [
        S.path({ d: "M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" })
      ]),

    copy: (size = 12, attrs) =>
      base(size, attrs, [
        S.rect({ width: 14, height: 14, x: 8, y: 8, rx: 2 }),
        S.path({ d: "M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2" })
      ]),

    retry: (size = 12, attrs) =>
      base(size, attrs, [
        S.path({ d: "M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8" }),
        S.path({ d: "M21 3v5h-5" }),
        S.path({ d: "M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16" }),
        S.path({ d: "M8 16H3v5" })
      ]),

    attach: (size = 14, attrs) =>
      base(size, attrs, [
        S.path({
          d:
            "m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l8.57-8.57A4 4 0 1 1 18 8.84l-8.59 8.57a2 2 0 0 1-2.83-2.83l8.49-8.48"
        })
      ]),

    template: (size = 14, attrs) =>
      base(size, attrs, [
        S.rect({ width: 18, height: 18, x: 3, y: 3, rx: 2 }),
        S.path({ d: "M12 3v18M3 9h18M3 15h18" })
      ]),

    globe: (size = 14, attrs) =>
      base(size, attrs, [
        S.circle({ cx: 12, cy: 12, r: 10 }),
        S.path({ d: "M12 2a14.5 14.5 0 0 0 0 20 14.5 14.5 0 0 0 0-20" }),
        S.path({ d: "M2 12h20" })
      ]),

    mic: (size = 14, attrs) =>
      base(size, attrs, [
        S.path({ d: "M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" }),
        S.path({ d: "M19 10v2a7 7 0 0 1-14 0v-2" }),
        S.line({ x1: 12, x2: 12, y1: 19, y2: 22 })
      ]),

    zap: (size = 12, attrs) =>
      base(size, attrs, [
        S.polygon({ points: "13 2 3 14 12 14 11 22 21 10 12 10 13 2" })
      ]),

    shield: (size = 12, attrs) =>
      base(size, attrs, [
        S.path({ d: "M20 13c0 5-3.5 7.5-7.7 8.9a1 1 0 0 1-.6 0C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.2-2.7a1 1 0 0 1 1.6 0C14.5 3.8 17 5 19 5a1 1 0 0 1 1 1z" })
      ])
  };

  App.icons = icons;
})(globalThis.BitosUI = globalThis.BitosUI || {});
