// New versions of the plan from a wish, one at a time, at the top left. The plan
// behind shows the one that is picked; nothing changes until it is accepted.
import { useState } from "react";
import Icon from "./icons.jsx";
import { plain } from "./words.js";

export default function Versions({ list, at, busy, onShow, onAccept, onDecline, onClose }) {
  const [more, setMore] = useState(() => window.innerWidth > 900);   // folded on a phone, where it would hide the plan
  const v = list.find((x) => x.n === at);
  return (
    <section className="suggest versions" aria-label="New versions">
      <button type="button" className="suggest-close" aria-label="Close the versions" title="Close the versions" onClick={onClose}><Icon name="close" size={16} /></button>
      <div className="pick" role="group" aria-label="Compare">
        <button type="button" className={at === 0 ? "on" : ""} aria-pressed={at === 0} onClick={() => onShow(0)}>Now</button>
        {list.map((x) => (
          <button key={x.n} type="button" className={at === x.n ? "on" : ""} aria-pressed={at === x.n} onClick={() => onShow(x.n)}>{x.n}</button>
        ))}
      </div>
      {!v && <p>Your plan as it is now. Pick a number to compare.</p>}
      {v && (
        <>
          <h2>{plain(v.title)}</h2>
          {more && <ul>{v.changes.map((c) => <li key={c}>{plain(c)}</li>)}</ul>}
          {more && v.notes.map((n) => <p key={n}>{plain(n)}</p>)}
          <div className="buttons">
            <button type="button" className="yes" disabled={busy} onClick={() => onAccept(v.n)}>Accept</button>
            <button type="button" disabled={busy} onClick={() => onDecline(v.n)}>Decline</button>
            <button type="button" className="plain" aria-expanded={more} onClick={() => setMore(!more)}>{more ? "Less" : "Details"}</button>
          </div>
        </>
      )}
    </section>
  );
}
