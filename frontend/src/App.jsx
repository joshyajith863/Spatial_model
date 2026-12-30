import { useEffect, useRef, useState } from "react";
import * as api from "./api.js";
import Chat from "./Chat.jsx";
import { lightOptions, understand } from "./commands.js";
import { CostView } from "./Cost.jsx";
import Icon from "./icons.jsx";
import PlanView from "./PlanView.jsx";
import Shelf from "./Shelf.jsx";
import Suggest, { gather } from "./Suggest.jsx";
import Versions from "./Versions.jsx";
import { Details, LightView } from "./Views.jsx";
import { createListener, speak, stopSpeaking, voiceStatus } from "./voice.js";

const FULL = document.fullscreenEnabled;
const PLAN_FILES = ".dxf,.ifc,.png,.jpg,.jpeg,.bmp,.tif,.tiff,.webp,.pdf";
const PRODUCT_FILES = ".glb,.png,.jpg,.jpeg,.webp";
const ACCEPT = { any: `${PLAN_FILES},.glb,.json`, plan: PLAN_FILES, floor: PLAN_FILES.replace(".ifc,", ""),
                 product: PRODUCT_FILES, design: ".json" };

// Answers that only the 3D view can show; "route" and "highlight" are drawn on the 2D plan too.
const IN_3D = ["teleport", "roof", "view", "doors", "outdoors", "look", "furnish", "quality"];
const FOR_VIEWER = [...IN_3D, "route", "highlight", "reload", "light", "floors"];

const NO_IDEA = "There is no such suggestion. Ask with /suggest.";
const START = ["Open a plan", "Open the example house"];
const UNITS = { millimet: "mm", centimet: "cm", met: "m", inch: "in", feet: "ft" };
const remember = (key, value) => { try { localStorage.setItem(key, value); } catch { /* private mode */ } };
const recall = (key) => { try { return localStorage.getItem(key); } catch { return null; } };
let serial = 0;
const message = (role, body) => ({ id: ++serial, role, ...(typeof body === "string" ? { text: body } : body) });
const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
const list = (parts) => (parts.length < 2 ? parts.join("") : `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}`);

export default function App() {
  const [full, setFull] = useState(false);
  const [plan, setPlan] = useState(null);          // { id, filename, floorplan }: the floor being worked on
  const [building, setBuilding] = useState(null);  // several floors: { id, name, levels }
  const [level, setLevel] = useState(0);
  const [env, setEnv] = useState(null);            // the last light and air report
  const [cost, setCost] = useState(null);          // the last cost estimate, for the whole building
  const [draft, setDraft] = useState(null);        // the start of a sentence for the chat box
  const [view, setView] = useState("plan");        // plan | 3d | light | cost | details
  const [marked, setMarked] = useState({ rooms: [], idea: null });
  const [here, setHere] = useState(null);          // the room the person is in
  const [picked, setPicked] = useState(null);      // the piece picked in 3D: { id, name }
  const [messages, setMessages] = useState(() => [message("app",
    "Open a floor plan and I will turn it into a house you can walk through, light and furnish. Everything works from here: type it, say it, or pick it from the commands.")]);
  const [busy, setBusy] = useState(0);
  const [menuOpen, setMenuOpen] = useState(false);
  const [shelfOpen, setShelfOpen] = useState(false);
  const [filter, setFilter] = useState({ group: null, text: "" });
  const [ideas, setIdeas] = useState([]);          // improvements for the plan as it is now
  const [declined, setDeclined] = useState(() => new Set());
  const [versions, setVersions] = useState(null);  // a redesign: { list: [{ n, title, floorplan, ... }], at }; at 0 is the plan now
  const [quiet, setQuiet] = useState(false);       // suggestions put away until asked for
  const [adding, setAdding] = useState(null);
  const [library, setLibrary] = useState(0);       // counts changes of the person's own products
  const [calibrating, setCalibrating] = useState(false);
  const [over, setOver] = useState(false);
  const [mic, setMic] = useState({ engine: "none", on: false, heard: "" });

  const frame = useRef(null);
  const ready = useRef(false);        // the 3D view has loaded and listens
  const waiting = useRef([]);         // messages for it until then
  const picker = useRef(null);
  const wanted = useRef("any");       // what the file picker was opened for
  const lastFile = useRef(null);      // to read the same plan again with another engine or unit
  const settings = useRef({ engine: "auto", pixelsPerMeter: "", units: "" });
  const aloud = useRef(recall("speak") === "1");
  const listener = useRef(null);
  const input = useRef(null);

  // --- the 3D view -----------------------------------------------------------------
  const source = building
    ? `/static/viewer.html?embed=1&src=${encodeURIComponent(api.buildingGlbUrl(building.id))}`
      + `&name=${encodeURIComponent(building.name)}&bps=${building.levels.map((l) => l.blueprint_id).join(",")}`
      + `&levels=${encodeURIComponent(building.levels.map((l) => l.name).join("|"))}`
    : plan && `/static/viewer.html?embed=1&src=${encodeURIComponent(api.glbUrl(plan.id))}&name=${encodeURIComponent(plan.filename)}`;

  function post(data) {
    if (ready.current) frame.current?.contentWindow?.postMessage(data, "*");
    else waiting.current.push(data);
  }
  const act3d = (actions) => post({ type: "spatial-copilot:actions", actions });
  useEffect(() => { ready.current = false; waiting.current = []; setPicked(null); }, [source]);
  useEffect(() => { post({ type: "spatial-copilot:pause", on: view !== "3d" }); }, [view, source]); // eslint-disable-line react-hooks/exhaustive-deps

  // --- plans and floors ------------------------------------------------------------
  function open(p) {
    setBuilding(null); setLevel(0); setEnv(null); setCost(null); setHere(null); setMarked({ rooms: [], idea: null });
    setPlan({ id: p.id, filename: p.filename, floorplan: p.floorplan });
    setIdeas([]); setDeclined(new Set()); setQuiet(false);
    setView("plan");
    history.replaceState(null, "", `#plan=${p.id}`);
  }
  async function openFloor(b, index, tellViewer = true) {
    const l = b.levels[index];
    const floorplan = l.floorplan && b !== building ? l.floorplan : await api.getFloorplan(l.blueprint_id);
    setPlan({ id: l.blueprint_id, filename: `${b.name} · ${l.name}`, floorplan });
    setIdeas([]);
    setLevel(index); setHere(null); setMarked({ rooms: [], idea: null });
    if (tellViewer) post({ type: "spatial-copilot:level", index });
    return l.name;
  }
  async function openBuilding(b, index = 0) {
    setBuilding(b); setEnv(null); setCost(null);
    history.replaceState(null, "", `#building=${b.id}`);
    await openFloor(b, index, false);
  }
  async function refresh(floorplan) {
    const next = floorplan || await api.getFloorplan(plan.id);
    setPlan((p) => ({ ...p, floorplan: next }));
    setMarked({ rooms: [], idea: null });
  }
  function followed() {    // a cupboard of the plan may have moved in the 3D view or in words
    if (plan) api.getFloorplan(plan.id).then((floorplan) => setPlan((p) => (p?.id === plan.id ? { ...p, floorplan } : p))).catch(() => {});
  }
  function changed(floorplan) {     // edited here: both views follow
    act3d([{ type: "reload" }]);
    return refresh(floorplan);
  }

  function summary(p) {
    const fp = p.floorplan, doors = fp.openings.filter((o) => o.kind === "door").length;
    const parts = [count(fp.rooms.length, "room"), count(doors, "door"), count(fp.openings.length - doors, "window")];
    if (fp.stairs?.length) parts.push(count(fp.stairs.length, "stair"));
    const several = fp.warnings.find((w) => w.startsWith("Several floors on one sheet"));
    const guessed = fp.warnings.some((w) => w.startsWith("Scale uncalibrated"));
    const unnamed = fp.rooms.filter((r) => !r.label).length;
    return {
      text: `${p.filename}: ${list(parts)}.${guessed ? " The scale is estimated, so sizes are too." : ""}${several ? ` ${several}` : ""}`,
      buttons: [several && { say: "Split into floors" }, { say: "Show the 3D model" }, guessed && { say: "Calibrate the scale" },
                unnamed > 1 && { say: "Review the plan" }].filter(Boolean),
    };
  }

  async function read(file) {
    if (/\.ifc$/i.test(file.name)) {
      const b = await api.uploadIfc(file);
      await openBuilding(b);
      setView("3d");
      return `${b.name}: ${count(b.levels.length, "floor")}. ${b.warnings.slice(-2).join(" ")}`;
    }
    lastFile.current = file;
    const p = await api.uploadBlueprint(file, settings.current);
    open(p);
    return summary(p);
  }
  const again = (what) => (lastFile.current ? read(lastFile.current) : `${what} It is used for the next plan you open.`);

  // --- files -------------------------------------------------------------------------
  function choose(kind) {
    wanted.current = kind;
    picker.current.accept = ACCEPT[kind];
    picker.current.click();
  }
  const ask = (kind, text) => () => { choose(kind); return { text, buttons: [{ label: "Choose a file", run: () => { choose(kind); } }] }; };

  async function take(file, kind) {
    if (kind === "design" || (kind === "any" && /\.json$/i.test(file.name))) {
      if (!plan) return "Open a plan first, then load the design into it.";
      setView("3d");
      const designer = await designs();
      return designer.loadFile(file);
    }
    if (kind === "floor") {
      const p = await api.uploadBlueprint(file, settings.current);
      const b = building ? await api.addLevel(building.id, p.id)
        : await api.createBuilding(plan.filename.replace(/\.[^.]+$/, ""), [plan.id, p.id]);
      await openBuilding(b, b.levels.length - 1);
      setView("3d");
      return { text: `${b.levels.at(-1).name} added. ${b.warnings.slice(-2).join(" ")}`, buttons: [{ say: "Show all floors" }, { say: "Go downstairs" }] };
    }
    const image = /\.(png|jpe?g|webp)$/i.test(file.name);
    if (kind === "any" && image && plan) {
      return { text: `Is ${file.name} a floor plan or a product for the house?`,
               buttons: [{ label: "A floor plan", run: () => read(file) }, { label: "A product", run: () => take(file, "product") }] };
    }
    if (kind === "product" || /\.glb$/i.test(file.name)) return added(await api.uploadProduct(file));
    return read(file);
  }

  // The furnisher inside the 3D view; it is there once the model has loaded.
  async function designs() {
    for (let i = 0; i < 100; i++) {
      const d = ready.current && frame.current?.contentWindow?.designer?.();
      if (d?.plans?.size) return d;
      await new Promise((r) => { setTimeout(r, 100); });
    }
    throw new Error("The 3D view did not open.");
  }

  // --- products ------------------------------------------------------------------------
  const roomName = (id) => { const r = plan?.floorplan.rooms.find((x) => x.id === id); return r ? (r.label || r.id).toLowerCase() : null; };
  async function place(what) {
    const done = await api.addToPlan(plan.id, { room: here, ...what });
    setLibrary((n) => n + 1);
    show(done.actions);
    return done.reply;
  }
  function added(p, text = "Added to your products.") {
    setLibrary((n) => n + 1);
    const flat = p.kind === "surface";
    const size = flat ? [p.width_m, p.height_m] : [p.width_m, p.depth_m, p.height_m];
    const spots = flat
      ? [here && { label: `Floor of the ${roomName(here)}`, run: () => place({ product: p.id, target: "floor" }) },
         here && { label: `Walls of the ${roomName(here)}`, run: () => place({ product: p.id, target: "wall" }) },
         { label: "Every floor", run: () => place({ product: p.id, target: "floor", room: null }) },
         { label: "Every wall", run: () => place({ product: p.id, target: "wall", room: null }) },
         { label: "Roof", run: () => place({ product: p.id, target: "roof", room: null }) },
         { label: "It is furniture", run: async () => added(await api.editProduct(p.id, { kind: "furniture" }), "Changed to furniture.") }]
      : [{ label: "Place it", run: () => place({ product: p.id }) },
         p.file === "image" && { label: "It is a material", run: async () => added(await api.editProduct(p.id, { kind: "surface" }), "Changed to a material.") }];
    return { text, items: [{
      title: p.name, image: p.file === "image" ? api.productFile(p.id) : null,
      lines: [`${size.map((v) => Math.round(v * 100)).join(" × ")} cm`,
              p.size_source === "guess" && `The size is a guess. Correct it like this: ${p.name.toLowerCase()} is ${flat ? "30 x 30 cm" : "180 cm wide"}`],
      buttons: plan ? spots.filter(Boolean) : [],
    }] };
  }

  // --- answers -----------------------------------------------------------------------------
  function show(actions = []) {
    for (const a of actions) {
      if (a.type === "teleport") setHere(a.room);
      if (a.type === "route" || a.type === "highlight") setMarked({ rooms: a.rooms || [], idea: null });
      if (a.type === "catalogue") { setFilter({ group: a.group || null, text: a.text || "" }); setShelfOpen(true); }
    }
    const forViewer = actions.filter((a) => FOR_VIEWER.includes(a.type));
    if (forViewer.length) act3d(forViewer);
    if (actions.some((a) => a.type === "furnish")) followed();
    if (actions.some((a) => IN_3D.includes(a.type))) setView("3d");
  }

  function priced(answer) {       // a reply about the cost, with its table
    const r = answer.result;
    if (!r) return answer.reply;
    setCost(r);
    return { text: answer.reply, cost: r, buttons: [
      { label: "Every item", run: DO.costTable },
      !r.settings.district && { say: "Use my location" },
      { label: r.transport.given ? "Change transport" : "Add transport", fill: "Transport is " },
      { label: "Change labour", fill: "Labour is " },
    ].filter(Boolean) };
  }
  function say(body, loud = false) {
    if (!body) return;
    const m = message("app", body);
    setMessages((l) => [...l.slice(-80), m]);
    if ((loud || aloud.current) && m.text) speak(m.text);
  }
  async function run(work, loud = false) {
    setBusy((n) => n + 1);
    try {
      say(await work(), loud);
    } catch (e) {
      say({ text: e.message, bad: true }, loud);
    } finally {
      setBusy((n) => n - 1);
    }
  }

  function send(text, loud = false) {
    setMessages((l) => [...l.slice(-80), message("me", text)]);
    const u = understand(text);
    run(async () => {
      if (!plan && (!u || u.plan)) return { text: "That needs a plan first.", buttons: START.map((s) => ({ say: s })) };
      if (u) return DO[u.act](u.groups);
      const answer = await api.assistant(plan.id, text, { room: here, picked: picked?.id || null });
      if (answer.here) setHere(answer.here);
      if (answer.changed) await refresh();
      if (answer.intent === "redesign" && answer.changed) { setEnv(null); setView((v) => (v === "light" ? "plan" : v)); }
      show(answer.actions);
      if (answer.result?.versions) {
        setVersions({ list: answer.result.versions.map((v, i) => ({ ...v, n: i + 1 })), at: 1 });
        setView("plan");
        const n = answer.result.versions.length;      // the panel at the top left has the rest
        return { text: `You want: ${answer.result.wish}. ${n === 1 ? "Here is one way" : `Here are ${n} ways`} to do it. These are sketches: an engineer must check the walls before anything is built.` };
      }
      if (answer.intent === "redesign" && answer.changed) return { text: answer.reply, buttons: [{ say: "Show the 3D model" }, { say: "Undo" }] };
      if (answer.intent === "unknown" && answer.reply.startsWith("Sorry, I didn't get that")) return { text: "I didn't get that. Try other words, or pick a command.", buttons: [{ label: "Show the commands", say: "Commands" }] };
      return answer.intent === "cost" ? priced(answer) : answer.reply;
    }, loud);
  }

  // --- redesigning --------------------------------------------------------------------------------
  const useVersion = (n) => send(`Use version ${n}`);
  function showVersion(n) {
    if (!versions) return "There are no versions. Ask for one, like: a bigger kitchen.";
    if (n && !versions.list.some((v) => v.n === n)) return `There is no version ${n}.`;
    setVersions((v) => ({ ...v, at: n }));
    setView("plan");
    return versions.list.find((v) => v.n === n)?.title;
  }
  function declineVersion(n = versions.at) {
    const left = versions.list.filter((v) => v.n !== n);
    setVersions(left.length ? { list: left, at: left[0].n } : null);
    return left.length ? `Declined version ${n}.` : "Declined. Your plan stays as it is.";
  }
  useEffect(() => { setVersions(null); }, [plan?.id, plan?.floorplan]);   // they were made from the plan as it was

  // --- suggestions ----------------------------------------------------------------------------
  const suggested = plan ? gather(ideas, plan.floorplan, declined) : [];
  useEffect(() => {      // the plan is new or was changed: the old ones no longer hold
    if (!plan) return undefined;
    let current = true;
    api.suggestions(plan.id).then((r) => { if (current) setIdeas(r.suggestions); }).catch(() => { if (current) setIdeas([]); });
    return () => { current = false; };
  }, [plan?.id, plan?.floorplan]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {      // the cost follows the plan too
    if (!cost) return undefined;
    let current = true;
    api.cost(plan.id).then((r) => { if (current) setCost(r); }).catch(() => {});
    return () => { current = false; };
  }, [plan?.floorplan, building?.levels]); // eslint-disable-line react-hooks/exhaustive-deps
  const apply = (s) => (s.idea ? api.applySuggestion(plan.id, s.idea.id) : api.acceptAssumptions(plan.id, [s.index]));
  async function accept(s) {
    if (!s) return NO_IDEA;
    await changed((await apply(s)).floorplan);
    return { text: `Done: ${s.title}.`, buttons: [{ say: "Undo" }] };
  }
  function decline(s) {
    if (!s) return NO_IDEA;
    setDeclined((d) => new Set([...d, s.key]));
    setMarked({ rooms: [], idea: null });
    return `Declined: ${s.title}.`;
  }
  function look(s) { setMarked({ rooms: s.rooms, idea: s.idea || s }); setView("plan"); }

  // --- the commands done in this app: names as in commands.js --------------------------------
  const floorAt = (g) => {
    const n = building.levels.length;
    if (g.up) return level + 1;
    if (g.down) return level - 1;
    if (g.name) return { ground: 0, first: 1, second: 2, third: 3, top: n - 1 }[g.name];
    return Number(g.n);
  };
  const edited = async (changes, text) => {
    const b = await api.editLevel(building.id, level, changes);
    setBuilding((old) => ({ ...old, levels: old.levels.map((l, i) => ({ ...l, ...b.levels[i], floorplan: undefined })), warnings: b.warnings }));
    act3d([{ type: "reload" }]);
    return text;
  };
  const oneFloor = { text: "This plan has one floor.", buttons: [{ say: "Add a floor above" }] };

  async function fullScreen(on = !full) {
    if (!FULL) throw new Error("This browser has no full screen for pages. On an iPhone, add the page to the home screen instead.");
    if (on === !!document.fullscreenElement) return;
    await (on ? document.documentElement.requestFullscreen({ navigationUI: "hide" }) : document.exitFullscreen());
  }
  const DO = {
    fullOn: async () => { await fullScreen(true); return "Full screen. Press Esc to leave."; },
    fullOff: async () => { await fullScreen(false); return "Back to the window."; },
    menu: () => { setMenuOpen(true); return "Pick one, or say it in your own words."; },
    pickPlan: ask("plan", "Choose a DXF, an image, a PDF or an IFC file. You can also drop it on the plan."),
    pickFloor: ask("floor", "Choose the plan of the floor above. Its stairs are lined up with this one."),
    pickProduct: ask("product", "Choose a photo or a .glb file of the product. A link to it works too: paste it here."),
    loadDesign: ask("design", "Choose the design file you saved."),
    example: async () => { lastFile.current = null; const p = await api.exampleHouse(); open(p); return summary(p); },
    view2d: () => { setView("plan"); return "The 2D plan."; },
    view3d: () => { setView("3d"); return "The 3D model. Drag to turn it, scroll to come closer."; },
    viewDetails: () => { setView("details"); return "Every room, door and window that was read."; },
    vr: async () => { setView("3d"); return (await frame.current?.contentWindow?.enterVR?.()) || "Put the headset on."; },
    quality: ({ q }) => { const high = /high|best/.test(q); show([{ type: "quality", high }]); return high ? "High quality. If it gets slow, say standard quality." : "Standard quality."; },
    labels: async () => {
      const r = await api.readLabels(plan.id);
      await changed(r.floorplan);
      return r.labelled ? `Named ${count(r.labelled, "room")} from the image; ${r.unlabelled} still without a name.` : "I found no room names in the image.";
    },
    review: async () => {
      const r = await api.review(plan.id, true);
      await changed(r.floorplan);
      setQuiet(false);
      return {
        text: [r.applied > 0 && `Named ${count(r.applied, "room")} ${r.source === "llm" ? "with the language model" : "by simple rules"}.`,
          r.suggestions > 0 && `${count(r.suggestions, "suggestion")} to decide on, at the top left.`,
          !r.applied && !r.suggestions && "Nothing to fix.", ...r.notes].filter(Boolean).join(" "),
        buttons: r.applied ? [{ say: "Undo" }] : [],
      };
    },
    suggest: async () => {
      setDeclined(new Set()); setQuiet(false);
      const fresh = await api.suggestions(plan.id);
      setIdeas(fresh.suggestions);
      const r = await api.review(plan.id, false);     // the model's doubts, without changing anything
      setPlan((p) => ({ ...p, floorplan: r.floorplan }));
      const all = gather(fresh.suggestions, r.floorplan, new Set());
      if (!all.length) return ["Nothing to suggest: windows, doors and neighbours look fine.", ...fresh.notes.filter((n) => !n.startsWith("Nothing")), ...r.notes].join(" ");
      return ["They are at the top left:", all.map((s, i) => `\n${i + 1}. ${s.title}`).join(""), "\nRules of thumb, not a building code check.", ...r.notes].join(" ");
    },
    showVersion: ({ n, nth }) => showVersion(nth ? { first: 1, second: 2, third: 3 }[nth] : Number(n)),
    accept: ({ n }) => (versions ? void useVersion(n || versions.at || versions.list[0].n) : accept(suggested[Number(n || 1) - 1])),
    decline: ({ n }) => (versions ? declineVersion(Number(n) || versions.at || versions.list[0].n) : decline(suggested[Number(n || 1) - 1])),
    acceptAll: async () => {
      const done = [];
      let fp = plan.floorplan;
      const doubts = suggested.filter((s) => !s.idea);
      if (doubts.length) {                // together: their numbers are those of the plan as it is now
        fp = (await api.acceptAssumptions(plan.id, doubts.map((s) => s.index))).floorplan;
        done.push(...doubts.map((s) => s.title.replace(/\?$/, "")));
      }
      for (const s of suggested.filter((x) => x.idea)) {   // each one changes the plan, so look the next one up again
        const now = gather((await api.suggestions(plan.id)).suggestions, null, declined).find((x) => x.key === s.key);
        if (now) { fp = (await apply(now)).floorplan; done.push(s.title); }
      }
      if (!done.length) return "There is nothing to accept.";
      await changed(fp);
      return `Done: ${done.join("; ")}. Undo takes back one step at a time.`;
    },
    declineAll: () => { setDeclined(new Set([...declined, ...suggested.map((s) => s.key)])); setMarked({ rooms: [], idea: null }); return "Declined. Ask with /suggest any time."; },
    showIdea: ({ n }) => { const s = suggested[Number(n || 1) - 1]; if (!s) return NO_IDEA; look(s); return s.change; },
    calibrate: () => {
      if (plan.floorplan.source_format !== "raster") return "This file already has real sizes; only images need it.";
      setCalibrating(true);
      return "Click both ends of a length you know, type the length and apply.";
    },
    ppm: async ({ n }) => {
      settings.current.pixelsPerMeter = n;
      if (plan.floorplan.source_format !== "raster") return "This file already has real sizes; only images need it.";
      const p = await api.setScale(plan.id, Number(n));
      await changed(p.floorplan);
      return `Scale set to ${n} pixels per metre.`;
    },
    engine: ({ engine }) => {
      settings.current.engine = { automatic: "auto", trained: "yolo" }[engine] || engine;
      return again(`Engine: ${settings.current.engine}.`);
    },
    units: ({ unit }) => {
      const key = Object.keys(UNITS).find((k) => unit.startsWith(k));
      settings.current.units = key ? UNITS[key] : unit;
      return again(`Drawing units: ${settings.current.units}.`);
    },
    download: () => {
      const a = document.createElement("a");
      a.href = building ? api.buildingGlbUrl(building.id) : api.glbUrl(plan.id);
      a.download = `${(building?.name || plan.filename).replace(/\.[^.]+$/, "")}.glb`;
      a.click();
      return "Downloading the 3D file.";
    },
    reload: async () => { await changed(); return "Reloaded."; },
    light: async ({ rest }) => {
      const options = lightOptions(rest || "");
      const report = building ? await api.environment("building", building.id, options) : await api.environment("blueprint", plan.id, options);
      setEnv(report);
      post({ type: "spatial-copilot:environment", report });
      setView((v) => (v === "3d" ? v : "light"));
      const bad = report.findings.filter((f) => f.severity === "warning");
      return {
        text: `${report.engine === "radiance" ? "Ray traced with Radiance" : "Worked out with daylight formulas"} for a ${options.climate.replace("_", " ")} climate. ${bad.length ? `${count(bad.length, "problem")}:` : "No problems found."}`,
        items: bad.slice(0, 6).map((f) => ({ title: f.message })),
        buttons: [{ say: "Which rooms are dark" }, { say: "Hide the light map" }],
      };
    },
    lightMap: async ({ v }) => {
      if (v === "hide") { act3d([{ type: "light", on: false }]); setView((now) => (now === "light" ? "plan" : now)); return "Light map hidden."; }
      if (!env) return DO.light({});
      act3d([{ type: "light", on: true }]);
      setView((now) => (now === "3d" ? now : "light"));
      return "Light map on. Blue is dim, orange is bright.";
    },
    costTable: async () => { if (!cost) setCost(await api.cost(plan.id)); setView("cost"); return "Every item. Labour and transport charges may vary."; },
    gps: async () => {
      if (!window.isSecureContext || !navigator.geolocation) {
        return { text: "The browser only gives the location on this computer (localhost) or over https. Tell me the district instead.", buttons: [{ label: "Name the place", fill: "The site is in " }] };
      }
      const at = await new Promise((done, failed) => { navigator.geolocation.getCurrentPosition(done, failed, { timeout: 15000, maximumAge: 600000 }); })
        .catch((e) => (e.code === 1 ? "The location is blocked. Allow it for this page in the browser" : "The location could not be found"));
      if (typeof at === "string") return { text: `${at}, or tell me the district.`, buttons: [{ label: "Name the place", fill: "The site is in " }] };
      return priced(await api.costHere(plan.id, at.coords.latitude, at.coords.longitude));
    },
    split: async () => {
      const b = await api.splitBlueprint(plan.id);
      await openBuilding(b);
      setView("3d");
      return `${count(b.levels.length, "floor")}: ${b.levels.map((l) => l.name).join(", ")}. ${b.warnings.slice(-1).join("")}`;
    },
    floor: async (g) => {
      if (!building) return oneFloor;
      const i = floorAt(g);
      if (!building.levels[i]) return `There is no such floor. Floors: ${building.levels.map((l, n) => `${n} ${l.name}`).join(", ")}.`;
      return `${await openFloor(building, i)}.`;
    },
    allFloors: () => { if (!building) return oneFloor; act3d([{ type: "floors" }]); setView("3d"); return "All floors."; },
    floorHeight: ({ n }) => (building ? edited({ height_m: Number(n) }, `${building.levels[level].name} is now ${n} m high, floor to floor.`) : oneFloor),
    shiftFloor: ({ dir, n, u }) => {
      if (!building) return oneFloor;
      const by = Number(n) * (u === "cm" ? 0.01 : 1), at = building.levels[level].offset;
      const [dx, dy] = { left: [-by, 0], right: [by, 0], up: [0, by], down: [0, -by] }[dir];
      return edited({ offset_x: at.x + dx, offset_y: at.y + dy }, `${building.levels[level].name} moved ${n} ${u} ${dir}.`);
    },
    bar: ({ v }) => { const on = /show|open/.test(v); setShelfOpen(on); return on ? "Click a piece to place it." : "Furniture closed."; },
    saveDesign: async () => { (await designs()).download(); return "Saved as house-design.json. Load it again any time."; },
    link: async ({ url }) => added(await api.productFromLink(url)),
    speakOn: () => { aloud.current = true; remember("speak", "1"); return "I will read my replies aloud."; },
    speakOff: () => { aloud.current = false; remember("speak", "0"); stopSpeaking(); return "Quiet now."; },
    clear: () => { setMessages([]); return "Cleared."; },
    status: async () => {
      const [llm, voice, engines] = await Promise.all([api.llmStatus(), voiceStatus(), api.buildingStatus()]);
      return { text: "Running on this computer:", items: [
        { title: `Language model: ${llm.enabled && llm.reachable ? llm.model : "off"}`, lines: [!(llm.enabled && llm.reachable) && (llm.last_error || "Start Ollama. Plain rules are used until then.")] },
        { title: `Speech: ${{ whisper: `Whisper (${voice.model})`, browser: "the browser's own", none: "not available" }[voice.engine]}`, lines: [voice.engine !== "whisper" && voice.hint] },
        { title: `Light engine: ${engines.radiance?.available ? "Radiance" : "daylight formulas"}`, lines: [!engines.radiance?.available && "pip install pyradiance for ray tracing."] },
      ] };
    },
  };

  // --- things that happen by themselves ----------------------------------------------------
  useEffect(() => {
    function onMessage(e) {
      const d = e.data || {};
      if (e.origin !== window.location.origin) return;
      if (d.type === "spatial-copilot:answer" && d.answer) {   // asked by voice inside VR
        setMessages((l) => [...l.slice(-80), message("me", d.answer.text), message("app", d.answer.reply)]);
        if (d.answer.changed) refresh().catch(() => {});
        const spot = d.answer.actions.find((a) => a.type === "teleport");
        if (spot || d.answer.here) setHere(spot?.room || d.answer.here);
      }
      if (d.type === "spatial-copilot:level" && building && d.index !== level) openFloor(building, Number(d.index) || 0, false).catch(() => {});
      if (d.type === "spatial-copilot:picked") setPicked(d.item);
      if (d.type === "spatial-copilot:design" && (!building || d.level === level)) followed();
      if (d.type === "spatial-copilot:say") say({ text: d.text, bad: true });
      if (d.type === "spatial-copilot:calibrated") run(async () => { await changed(); return "Scale corrected. Sizes are now real."; });
    }
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  });

  useEffect(() => {      // Esc and the browser's own keys change it too
    const seen = () => setFull(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", seen);
    return () => document.removeEventListener("fullscreenchange", seen);
  }, []);
  useEffect(() => {
    voiceStatus().then((s) => {
      listener.current = createListener(s.engine, (heard) => setMic((m) => ({ ...m, heard })));
      setMic((m) => ({ ...m, engine: s.engine }));
    });
    const [, kind, id] = /^#(plan|building)=([\w-]+)$/.exec(window.location.hash) || [];
    if (id) {   // the page was reloaded: carry on, if the server still has it
      (kind === "plan" ? api.getBlueprint(id).then((p) => { open(p); say(summary(p)); }) : api.getBuilding(id).then((b) => openBuilding(b)))
        .catch(() => history.replaceState(null, "", window.location.pathname));
    }
    input.current?.focus();
    return () => listener.current?.close();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // --- talking ---------------------------------------------------------------------------------
  async function down(e) {
    e.preventDefault();
    e.currentTarget.setPointerCapture?.(e.pointerId);
    try {
      await listener.current.start();
      setMic((m) => ({ ...m, on: true, heard: "" }));
    } catch (err) {
      say({ text: `Microphone: ${err.message}`, bad: true });
    }
  }
  async function up() {
    if (!mic.on) return;
    setMic((m) => ({ ...m, on: false }));
    const got = await listener.current.stop();
    let text = got.text;
    if (got.audio) {
      if (got.audio.size < 1200) { say("Hold the button while you talk."); return; }
      setBusy((n) => n + 1);
      try {
        text = (await api.transcribe(plan?.id, got.audio, got.ext)).text;
      } catch (err) {
        say({ text: err.message, bad: true });
        return;
      } finally {
        setBusy((n) => n - 1);
      }
    }
    if (text) send(text, true); else say("I heard nothing. Try again, a bit closer.");
  }

  async function pickPiece(p, own) {
    if (!plan) { say({ text: "Open a plan first, then place it.", buttons: START.map((s) => ({ say: s })) }); return; }
    if (own && p.kind === "surface") { say(added(p, "Where should it go?")); return; }
    setAdding(p.id);
    try {
      say(await place(own ? { product: p.id } : { catalogue: p.id }));
    } catch (e) {
      say({ text: e.message, bad: true });
    } finally {
      setAdding(null);
    }
  }

  const version = versions?.list.find((v) => v.n === versions.at);
  const hasKitchen = plan?.floorplan.rooms.some((r) => /kitchen/i.test(r.label || ""));
  const chips = !plan ? START
    : picked && view === "3d" ? ["Turn it", "Push it against the wall", "Copy it", "Remove it"]
      : messages.length < 4 ? ["Put a sofa in the living room", hasKitchen ? "A bigger kitchen and a second bathroom" : "Check the light and air", "Estimate the cost"] : [];
  const views = [["plan", "2D plan"], ["3d", "3D"], ...(env ? [["light", "Light"]] : []), ...(cost ? [["cost", "Cost"]] : []), ["details", "Details"]];

  return (
    <div className="app"
         onDragOver={(e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); setOver(true); } }}
         onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setOver(false); }}
         onDrop={(e) => {
           e.preventDefault(); setOver(false);
           const f = e.dataTransfer.files[0];
           if (f) run(() => take(f, "any"));
         }}>
      <main className={`stage ${shelfOpen ? "stage--shelf" : ""}`}>
        {source && (
          <iframe ref={frame} className={`layer ${view === "3d" ? "layer--on" : ""}`} title="3D model" src={source}
                  allow="microphone; xr-spatial-tracking; fullscreen" tabIndex={view === "3d" ? 0 : -1}
                  onLoad={() => {
                    ready.current = true;
                    if (building) post({ type: "spatial-copilot:level", index: level });
                    if (env) post({ type: "spatial-copilot:environment", report: env });
                    waiting.current.splice(0).forEach(post);
                  }} />
        )}
        {plan && view === "plan" && (
          <div className="layer layer--on">{version
            ? <PlanView floorplan={version.floorplan} highlight={version.rooms} walls={version.walls} />
            : <PlanView floorplan={plan.floorplan} highlight={marked.rooms} idea={marked.idea} />}</div>
        )}
        {plan && view === "light" && env && (
          <div className="layer layer--on layer--scroll"><LightView env={env} floorplan={plan.floorplan} building={building} level={level} /></div>
        )}
        {plan && view === "cost" && cost && (
          <div className="layer layer--on layer--scroll"><CostView cost={cost} onFill={(text) => setDraft({ text })} /></div>
        )}
        {plan && view === "details" && <div className="layer layer--on layer--scroll"><Details floorplan={plan.floorplan} /></div>}
        {!plan && (
          <div className="empty">
            <h2>Drop a floor plan here</h2>
            <p>DXF, image, PDF or IFC</p>
          </div>
        )}

        {plan && (
          <div className="corner">
            <div className="bars">
              <nav className="bar" aria-label="Views">
                {views.map(([key, label]) => (
                  <button key={key} type="button" className={view === key ? "on" : ""} aria-pressed={view === key} onClick={() => setView(key)}>{label}</button>
                ))}
                <button type="button" title="Walk through it with a headset" onClick={() => run(DO.vr)}>VR</button>
              </nav>
              {building && (
                <nav className="bar" aria-label="Floors">
                  {building.levels.map((l, i) => ({ l, i })).map(({ l, i }) => (
                  <button key={l.blueprint_id} type="button" className={i === level ? "on" : ""} aria-pressed={i === level}
                          onClick={() => run(async () => { await openFloor(building, i); })}>{l.name}</button>
                ))}
                </nav>
              )}
            </div>
            {versions && view === "plan" && (
              <Versions list={versions.list} at={versions.at} busy={busy > 0} onShow={showVersion} onAccept={useVersion}
                        onDecline={(n) => { declineVersion(n); }} onClose={() => setVersions(null)} />
            )}
            {!versions && suggested.length > 0 && !quiet && (view === "plan" || view === "3d") && (
              <Suggest list={suggested} busy={busy > 0} onShow={look} onClose={() => setQuiet(true)}
                       onAccept={(s) => run(() => accept(s))} onDecline={(s) => run(async () => decline(s))} />
            )}
          </div>
        )}
        {FULL && (
          <button type="button" className="full" aria-label={full ? "Leave full screen" : "Full screen"} title={full ? "Leave full screen (Esc)" : "Full screen"}
                  onClick={() => fullScreen().catch((e) => say({ text: e.message, bad: true }))}><Icon name={full ? "unfull" : "full"} size={18} /></button>
        )}
        {plan && picked && view === "3d" && !shelfOpen && <p className="picked">{picked.name}</p>}
        {plan && !calibrating && (
          <Shelf open={shelfOpen} onOpen={setShelfOpen} filter={filter} onFilter={setFilter} version={library} adding={adding}
                 onPick={pickPiece}
                 onDelete={(p) => run(async () => { await api.deleteProduct(p.id); setLibrary((n) => n + 1); act3d([{ type: "furnish" }]); return `${p.name} deleted from your products.`; })} />
        )}
        {calibrating && (
          <div className="over">
            <iframe title="Calibrate the scale" src={`/static/calibrate.html?id=${plan.id}`} />
            <button type="button" onClick={() => setCalibrating(false)}>Done</button>
          </div>
        )}
        {over && <div className="drop">Drop it here</div>}
      </main>

      <Chat messages={messages} busy={busy > 0} chips={chips} onSend={send} onDo={(work) => run(async () => work())}
            onAttach={() => choose("any")} menuOpen={menuOpen} setMenuOpen={setMenuOpen} inputRef={input} draft={draft}
            mic={{ available: mic.engine !== "none", on: mic.on, heard: mic.heard, down, up }} />
      <input ref={picker} type="file" hidden aria-label="File"
             onChange={(e) => { const f = e.target.files[0]; e.target.value = ""; if (f) run(() => take(f, wanted.current)); }} />
    </div>
  );
}
