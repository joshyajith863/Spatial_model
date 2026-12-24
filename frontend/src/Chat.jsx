// The chat: messages, the box to type in, and the commands menu.
import { plain } from "./words.js";
import { useEffect, useMemo, useRef, useState } from "react";
import { GROUPS, begun, search } from "./commands.js";
import { CostCard } from "./Cost.jsx";
import Icon, { Ring } from "./icons.jsx";

// A reply comes in word by word. The words are all there at once for screen readers.
function Words({ text }) {
  const parts = useMemo(() => text.split(/(\s+)/), [text]);
  const step = Math.min(22, 900 / parts.length);
  return parts.map((w, i) => (/\S/.test(w)
    ? <span key={i} className="word" style={{ animationDelay: `${i * step}ms` }}>{w}</span> : w));
}

export function Menu({ query, onPick, onClose }) {
  const [group, setGroup] = useState(GROUPS[0]);
  const [at, setAt] = useState(0);
  const list = useRef(null);
  const words = query.trim();
  const found = words ? search(words) : search("").filter((c) => c.group === group);
  useEffect(() => setAt(0), [words, group]);
  useEffect(() => { list.current?.children[at]?.scrollIntoView({ block: "nearest" }); }, [at]);

  useEffect(() => {
    function onKey(e) {
      const turn = { ArrowDown: 1, ArrowUp: -1 }[e.key];
      if (turn) setAt((n) => (found.length ? (n + turn + found.length) % found.length : 0));
      else if (e.key === "Enter" && found[at]) onPick(found[at]);
      else if (e.key === "Tab" && found[at]) onPick(found[at], true);
      else if (e.key === "Escape") onClose();
      else return;
      e.preventDefault();
      e.stopPropagation();
    }
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  });

  if (words && !found.length) return null;
  return (
    <div className="menu" role="dialog" aria-label="Commands">
      {!words && (
        <div className="menu-groups">
          {GROUPS.map((g) => (
            <button key={g} type="button" className={g === group ? "on" : ""} onClick={() => setGroup(g)}>{g}</button>
          ))}
        </div>
      )}
      <ul ref={list}>
        {found.map((c, i) => (
          <li key={c.say}>
            <button type="button" className={i === at ? "on" : ""} onMouseMove={() => setAt(i)} onClick={() => onPick(c)}>
              <span>{c.say.trimEnd()}{c.fill && c.say.endsWith(" ") ? " …" : ""}</span>
              {c.hint && <small>{c.hint}</small>}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}

// A small see-through box at the bottom left of the plan. Above it: the latest
// answer, or the whole conversation when drawn up.
export default function Chat({ messages, busy, chips, onSend, onAttach, onDo, mic, menuOpen, setMenuOpen, inputRef, draft }) {
  const [text, setText] = useState("");
  const [all, setAll] = useState(false);
  const [closed, setClosed] = useState(null);       // the answer that was put away
  const end = useRef(null);
  const slash = /^[/\\]/.test(text) && !begun(text.slice(1));
  const menu = menuOpen || slash;
  const last = messages.at(-1)?.id ?? null;
  const asked = messages.findLastIndex((m) => m.role === "me");
  const shown = all ? messages : messages.slice(Math.max(asked, 0));
  const visible = !menu && (busy || all || (shown.length > 0 && closed !== last));

  useEffect(() => {      // to the newest message; a long one from its first line
    const log = end.current?.parentElement, newest = end.current?.previousElementSibling;
    if (!log) return;
    const top = newest && newest.offsetHeight > log.clientHeight * 0.8 ? newest.offsetTop - log.offsetTop - 14 : log.scrollHeight;
    log.scrollTo({ top, behavior: "smooth" });
  }, [last, busy, all]);
  useEffect(() => {
    const el = inputRef.current;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 110)}px`;
  }, [text, mic.heard, inputRef]);

  function fill(words) { setMenuOpen(false); setText(words); inputRef.current?.focus(); }
  useEffect(() => { if (draft) fill(draft.text); }, [draft]); // eslint-disable-line react-hooks/exhaustive-deps

  function send(what) {
    const said = what.replace(/^[/\\]\s*/, "").trim();
    if (!said || busy) return;
    setText("");
    setMenuOpen(false);
    onSend(said);
  }
  function pick(command, onlyFill) {
    setMenuOpen(false);
    if (command.fill || onlyFill) fill(command.say); else send(command.say);
  }

  return (
    <section className="chat" aria-label="Chat">
      {visible && (
        <div className={`talk ${all ? "talk--all" : ""}`}>
          <div className="log" aria-live="polite">
            {shown.map((m) => (
              <div key={m.id} className={`msg msg--${m.role} ${m.bad ? "msg--bad" : ""}`}>
                {m.text && <p>{m.role === "app" ? <Words text={plain(m.text)} /> : m.text}</p>}
                {m.cost && <CostCard cost={m.cost} />}
                {m.items?.length > 0 && (
                  <ul className="cards">
                    {m.items.map((it, i) => (
                      <li key={i} className="card">
                        {it.image && <img src={it.image} alt="" />}
                        <b>{plain(it.title)}</b>
                        {it.lines?.filter(Boolean).map((l, j) => <span key={j}>{plain(l)}</span>)}
                        <Buttons list={it.buttons} busy={busy} onSend={send} onDo={onDo} onFill={fill} />
                      </li>
                    ))}
                  </ul>
                )}
                <Buttons list={m.buttons} busy={busy} onSend={send} onDo={onDo} onFill={fill} />
              </div>
            ))}
            {busy && <Ring />}
            <div ref={end} />
          </div>
          <div className="talk-tools">
            {messages.length > 1 && (
              <button type="button" aria-label={all ? "Show only the latest answer" : "Show the whole chat"} title={all ? "Only the latest answer" : "The whole chat"}
                      aria-expanded={all} onClick={() => setAll(!all)}><Icon name={all ? "down" : "up"} size={16} /></button>
            )}
            <button type="button" aria-label="Close the answer" title="Close" onClick={() => { setAll(false); setClosed(last); }}><Icon name="close" size={16} /></button>
          </div>
        </div>
      )}
      {menu && <Menu query={slash ? text.slice(1) : ""} onPick={pick} onClose={() => { setMenuOpen(false); if (slash) setText(""); }} />}
      {!menu && chips.length > 0 && (
        <div className="chips">
          {chips.map((c) => <button key={c} type="button" disabled={busy} onClick={() => send(c)}>{c}</button>)}
        </div>
      )}
      <form className="box" onSubmit={(e) => { e.preventDefault(); send(text); }}>
        <button type="button" className={`icon ${menu ? "on" : ""}`} aria-label="Commands" title="Commands" aria-expanded={menu}
                onClick={() => { if (slash) setText(""); setMenuOpen(!menu); }}><Icon name="menu" /></button>
        <textarea ref={inputRef} rows={1} value={mic.on ? mic.heard : text} readOnly={mic.on} aria-label="Message"
                  placeholder={mic.on ? "" : "Ask, or / for commands"}
                  onChange={(e) => setText(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); send(text); }
                  }} />
        <button type="button" className="icon" aria-label="Attach a plan or a product" title="Attach a plan or a product" onClick={onAttach}><Icon name="attach" /></button>
        {mic.available && (
          <button type="button" className={`icon mic ${mic.on ? "on" : ""}`} aria-label="Hold to talk" title="Hold to talk" disabled={busy}
                  onPointerDown={mic.down} onPointerUp={mic.up} onPointerCancel={mic.up}><Icon name="mic" /></button>
        )}
        <button type="submit" className="icon send" aria-label="Send" disabled={busy || !text.trim()}><Icon name="send" /></button>
      </form>
    </section>
  );
}

// A button says something in the chat ({ say }), does something ({ label, run }), or
// starts a sentence for the person to finish ({ label, fill }).
function Buttons({ list, busy, onSend, onDo, onFill }) {
  if (!list?.length) return null;
  return (
    <div className="buttons">
      {list.map((b) => (
        <button key={b.label || b.say} type="button" disabled={busy}
                onClick={() => (b.run ? onDo(b.run) : b.fill ? onFill(b.fill) : onSend(b.say))}>{b.label || b.say}</button>
      ))}
    </div>
  );
}
