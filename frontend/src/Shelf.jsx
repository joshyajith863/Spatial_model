// The furniture drawer: a see-through strip over the bottom of the plan that
// is drawn up from its tab and scrolls sideways.
import { useEffect, useRef, useState } from "react";
import { catalogue, productFile, products } from "./api.js";
import Icon, { Ring } from "./icons.jsx";

const NAMES = { sofa: "Sofas", chair: "Chairs", stool: "Stools", table: "Tables", desk: "Desks", bed: "Beds",
                cabinet: "Storage", rug: "Rugs", lamp: "Lamps", mirror: "Mirrors", picture: "Pictures" };
const cm = (m) => Math.round(m * 100);

export default function Shelf({ open, onOpen, filter, onFilter, onPick, onDelete, version, adding }) {
  const [data, setData] = useState(null);      // { groups, rated, products }
  const [mine, setMine] = useState([]);
  const [error, setError] = useState("");
  const strip = useRef(null);

  useEffect(() => {
    if (!open || filter.group === "mine") return undefined;
    let current = true;
    setError("");
    catalogue(filter.group, filter.text)
      .then((d) => { if (current) { setData(d); strip.current?.scrollTo({ left: 0 }); } })
      .catch((e) => current && setError(e.message));
    return () => { current = false; };
  }, [open, filter.group, filter.text]);

  useEffect(() => {
    if (open) products().then((list) => setMine(list.filter((p) => !p.builtin && !p.photo_url))).catch(() => {});
  }, [open, version]);

  // A mouse wheel turns the strip sideways. React's wheel listener cannot stop the page's own scroll.
  useEffect(() => {
    const el = strip.current;
    if (!el) return undefined;
    const turn = (e) => {
      if (Math.abs(e.deltaY) <= Math.abs(e.deltaX)) return;
      e.preventDefault();
      el.scrollLeft += e.deltaY;
    };
    el.addEventListener("wheel", turn, { passive: false });
    return () => el.removeEventListener("wheel", turn);
  }, []);

  const step = (way) => strip.current?.scrollBy({ left: way * strip.current.clientWidth * 0.8, behavior: "smooth" });
  const own = filter.group === "mine";
  const list = own ? mine : data?.products;
  return (
    <section className={`shelf ${open ? "shelf--open" : ""}`} aria-label="Furniture">
      <button type="button" className="shelf-tab" aria-expanded={open} onClick={() => onOpen(!open)}>
        <Icon name="sofa" /> Furniture <span className="shelf-arrow"><Icon name="up" size={16} /></span>
      </button>
      <div className="shelf-body" inert={open ? undefined : ""}>
        <div className="shelf-groups">
          {["", ...(data?.groups || Object.keys(NAMES)), "mine"].map((g) => (
            <button key={g} type="button" className={(filter.group || "") === g ? "on" : ""}
                    onClick={() => onFilter({ group: g || null, text: "" })}>
              {g === "" ? (data?.rated ? "Top rated" : "All") : g === "mine" ? "Yours" : NAMES[g] || g}
            </button>
          ))}
          {filter.text && (
            <button type="button" className="on" onClick={() => onFilter({ ...filter, text: "" })}>
              “{filter.text}” <Icon name="close" size={12} />
            </button>
          )}
        </div>
        <div className="shelf-row">
          <button type="button" className="shelf-step" aria-label="Scroll left" onClick={() => step(-1)}><Icon name="left" /></button>
          <div className="shelf-strip" ref={strip} tabIndex={0}>
            {!list && !error && <Ring />}
            {error && <p className="shelf-note">{error}</p>}
            {own && list.length === 0 && (
              <p className="shelf-note">Nothing here yet. Attach a photo or a .glb file in the chat, or paste a product link.</p>
            )}
            {!own && list?.length === 0 && <p className="shelf-note">Nothing matches.</p>}
            {(list || []).map((p) => (
              <article key={p.id} className="piece">
                <button type="button" className="piece-add" disabled={!!adding} onClick={() => onPick(p, own)}
                        title={`Place ${p.name}`}>
                  <span className="piece-photo">
                    {(!own || p.file === "image")
                      ? <img src={own ? productFile(p.id) : p.photo} alt="" loading="lazy" />
                      : <Icon name="sofa" size={40} />}
                    {adding === p.id && <span className="piece-busy"><Ring size={26} /></span>}
                  </span>
                  <span className="piece-name">{p.name}</span>
                  <span className="piece-size">
                    {p.kind === "surface" ? `${cm(p.width_m)} × ${cm(p.height_m)} cm`
                      : `${cm(p.width_m)} × ${cm(p.depth_m)} × ${cm(p.height_m)} cm`}
                  </span>
                </button>
                {p.rating && (
                  <a className="piece-stars" href={p.url} target="_blank" rel="noreferrer"
                     title={`${p.rating} of 5 from ${p.ratings.toLocaleString()} Amazon ratings, 2023`}>
                    <b>★ {p.rating.toFixed(1)}</b> {p.ratings.toLocaleString()}
                  </a>
                )}
                {own && (
                  <button type="button" className="piece-delete" aria-label={`Delete ${p.name}`} onClick={() => onDelete(p)}>
                    <Icon name="close" size={14} />
                  </button>
                )}
              </article>
            ))}
          </div>
          <button type="button" className="shelf-step" aria-label="Scroll right" onClick={() => step(1)}><Icon name="right" /></button>
        </div>
        <p className="shelf-credit">
          Models and photos © Amazon.com, <a href="https://amazon-berkeley-objects.s3.amazonaws.com/index.html" target="_blank" rel="noreferrer">Amazon
          Berkeley Objects</a>, <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>, textures reduced
          {data?.rated && <>. Stars: <a href="https://amazon-reviews-2023.github.io/" target="_blank" rel="noreferrer">Amazon Reviews 2023</a></>}
        </p>
      </div>
    </section>
  );
}
