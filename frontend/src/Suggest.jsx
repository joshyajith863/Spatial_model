// Suggestions for the plan, one at a time, at the top left: accept, decline, or look first.
import Icon from "./icons.jsx";
import { plain } from "./words.js";

// Improvements (worked out from the plan) and the review's doubts (language model or rules) in one list.
export function gather(ideas, floorplan, declined) {
  const name = (text) => (text || "").replace(/room_\d+/g, (id) => {
    const label = floorplan.rooms.find((r) => r.id === id)?.label;
    return label ? `the ${label.toLowerCase()}` : id.replace("_", " ");
  });
  const doubts = (floorplan?.assumptions || []).flatMap((a, index) => (a.op && !a.applied ? [{
    key: `${a.target}: ${a.claim}`, index,
    title: `${a.target.charAt(0).toUpperCase()}${a.target.slice(1).replace("_", " ")}: ${a.claim.replace(/\?/g, "")}?`,
    why: name(a.reason), change: `${Math.round(a.confidence * 100)}% sure, ${a.source === "llm" ? "from the language model" : "by rules"}.`,
    rooms: /^room_\d+$/.test(a.target) ? [a.target] : [floorplan.stairs?.[a.op.stair]?.room_id].filter(Boolean), ops: [a.op],
  }] : []));
  return [...ideas.map((s) => ({ key: s.id, idea: s, title: s.title, why: s.why, change: s.change, rooms: s.rooms })), ...doubts]
    .filter((s) => !declined.has(s.key));
}

export default function Suggest({ list, busy, onAccept, onDecline, onShow, onClose }) {
  const s = list[0];
  return (
    <section key={s.key} className="suggest" aria-label="Suggestion">
      <button type="button" className="suggest-close" aria-label="Hide suggestions" title="Hide suggestions" onClick={onClose}><Icon name="close" size={16} /></button>
      {list.length > 1 && <small>{list.length} suggestions</small>}
      <h2>{plain(s.title)}</h2>
      {s.why && <p>{plain(s.why)}</p>}
      {s.change && <p>{plain(s.change)}</p>}
      <div className="buttons">
        <button type="button" className="yes" disabled={busy} onClick={() => onAccept(s)}>Accept</button>
        <button type="button" disabled={busy} onClick={() => onDecline(s)}>Decline</button>
        <button type="button" className="plain" onClick={() => onShow(s)}>Show on plan</button>
      </div>
    </section>
  );
}
