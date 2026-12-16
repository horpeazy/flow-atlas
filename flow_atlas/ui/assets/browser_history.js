// Browser-only chat storage. User content is always inserted as text.
const STORAGE_KEY = "flow-atlas-saved-chats-v1";

export default function ({ parentElement, data, setTriggerValue }) {
  const root = parentElement.querySelector("#flow-atlas-history");
  const current = data?.current || {};
  let chats = [];
  let error = "";

  function read() {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (!stored) return [];
    const parsed = JSON.parse(stored);
    if (!Array.isArray(parsed)) throw new Error("Saved chats have an invalid format.");
    return parsed.filter((chat) => chat && typeof chat.id === "string" &&
      Array.isArray(chat.messages));
  }

  function write(next) {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      chats = next;
      error = "";
      return true;
    } catch (_err) {
      error = "Browser storage is unavailable or full. Delete an old chat or check browser settings.";
      return false;
    }
  }

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function button(label, className, onClick, ariaLabel) {
    const node = element("button", className, label);
    node.type = "button";
    if (ariaLabel) node.setAttribute("aria-label", ariaLabel);
    node.onclick = onClick;
    return node;
  }

  function firstMessageTitle(messages) {
    const first = messages.find((message) => message.role === "user" && message.content?.trim());
    return first?.content.trim().split("\n")[0].slice(0, 56) || "New chat";
  }

  try {
    chats = read();
    // Replace the old small-talk placeholder once; manually renamed chats stay unchanged.
    const migrated = chats.map((chat) => chat.title === "Conversation" && chat.title_locked === false
      ? { ...chat, title: firstMessageTitle(chat.messages), title_locked: true }
      : chat);
    if (migrated.some((chat, index) => chat !== chats[index])) write(migrated);
    if (data?.command?.kind === "clear") {
      write([]);
    } else if (data?.command?.kind === "delete") {
      write(chats.filter((chat) => chat.id !== data.command.id));
    }
    if (current.messages?.length) {
      const previous = chats.find((chat) => chat.id === current.id);
      const title = previous?.title || firstMessageTitle(current.messages);
      const messages = current.messages;
      if (!previous || JSON.stringify(previous.messages) !== JSON.stringify(messages)) {
        const updated = { id: current.id, title, title_locked: true,
          updated: Date.now(), messages };
        write([updated, ...chats.filter((chat) => chat.id !== current.id)]);
      }
    }
  } catch (_err) {
    error = "Saved chats could not be read in this browser. No changes were made.";
  }

  function render(menu = "", confirm = "") {
    root.replaceChildren();
    root.appendChild(element("div", "history-brand", "Flow Atlas"));
    root.appendChild(button("＋  New chat", "history-new", () =>
      setTriggerValue("action", { kind: "new" })));

    const heading = element("div", "history-section");
    heading.appendChild(element("h2", "history-section-title", "Chats"));
    if (chats.length) {
      heading.appendChild(button("⋯", "history-more", () => render(menu === "all" ? "" : "all"),
        "Chat options"));
    }
    root.appendChild(heading);

    if (menu === "all") {
      const options = element("div", "history-options");
      if (confirm === "all") {
        options.appendChild(element("p", "history-confirm-text", "Delete all saved chats?"));
        options.appendChild(button("Cancel", "history-option", () => render()));
        options.appendChild(button("Delete all chats", "history-option danger", () =>
          setTriggerValue("action", { kind: "clear" })));
      } else {
        options.appendChild(button("Delete all chats", "history-option danger", () =>
          render("all", "all")));
      }
      root.appendChild(options);
    }

    if (error) root.appendChild(element("p", "history-error", error));
    if (!chats.length) {
      root.appendChild(element("p", "history-empty", "Saved chats appear here."));
    } else {
      const list = element("div", "history-list");
      for (const chat of chats) {
        const title = chat.title || "Untitled chat";
        const wrapper = element("div", "history-entry");
        const row = element("div", `history-row ${chat.id === current.id ? "active" : ""}`);
        const open = button(title, "history-chat", () =>
          setTriggerValue("action", { kind: "open", chat }));
        open.title = title;
        row.appendChild(open);
        row.appendChild(button("⋯", "history-row-more", () =>
          render(menu === chat.id ? "" : chat.id), `Options for ${title}`));
        wrapper.appendChild(row);
        if (menu === chat.id) {
          const options = element("div", "history-options chat-options");
          if (confirm === "rename") {
            const field = element("input", "history-rename");
            field.type = "text";
            field.value = title;
            field.maxLength = 56;
            field.setAttribute("aria-label", `Rename ${title}`);
            const saveTitle = () => {
              const renamed = field.value.trim().replace(/\s+/g, " ");
              if (!renamed) return;
              write(chats.map((item) => item.id === chat.id
                ? { ...item, title: renamed, title_locked: true } : item));
              render();
            };
            field.onkeydown = (event) => {
              if (event.key === "Enter") saveTitle();
              if (event.key === "Escape") render();
            };
            options.appendChild(field);
            options.appendChild(button("Save name", "history-option", saveTitle));
            options.appendChild(button("Cancel", "history-option", () => render()));
            queueMicrotask(() => field.focus());
          } else if (confirm === chat.id) {
            options.appendChild(element("p", "history-confirm-text", `Delete “${title}”?`));
            options.appendChild(button("Cancel", "history-option", () => render()));
            options.appendChild(button("Delete chat", "history-option danger", () =>
              setTriggerValue("action", { kind: "delete", id: chat.id })));
          } else {
            options.appendChild(button("Rename", "history-option", () =>
              render(chat.id, "rename")));
            options.appendChild(button("Delete chat", "history-option danger", () =>
              render(chat.id, chat.id)));
          }
          wrapper.appendChild(options);
        }
        list.appendChild(wrapper);
      }
      root.appendChild(list);
    }
    root.appendChild(element("p", "history-privacy", "Saved in this browser only"));
  }

  render();
}
