(function (App) {
  "use strict";

  App.config = {
    STORAGE_KEY: "bitos_chat_ui_v1",
    MAX_LOG_ENTRIES: 40,
    DEFAULT_PARAMS: Object.freeze({
      temperature: 0.8,
      topP: 0.95,
      maxTokens: 2048,
      systemPrompt: ""
    }),
    STARTERS: Object.freeze([
      {
        icon: "💡",
        title: "Explain a concept",
        desc: "Break down a complex idea with a simple analogy.",
        prompt: "Explain how transformer attention works, using a simple analogy and a short example."
      },
      {
        icon: "⌨️",
        title: "Write some code",
        desc: "Generate a clean, commented, runnable snippet.",
        prompt: "Write a clean, well-commented Python function that reads a JSON file and returns only the keys whose values are numbers."
      },
      {
        icon: "📝",
        title: "Summarize text",
        desc: "Turn long content into crisp bullet points.",
        prompt: "Summarize the following text in five concise bullet points and one takeaway:\n\n"
      },
      {
        icon: "🐞",
        title: "Debug an error",
        desc: "Find the root cause and the smallest fix.",
        prompt: "Help me debug this error. Explain the likely root cause first, then give the smallest fix:\n\n"
      }
    ])
  };
})(globalThis.BitosUI = globalThis.BitosUI || {});
