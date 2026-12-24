// Everything the chat can do. Each command has:
//   say     what it looks like in words: shown in the menu and sent when picked
//   match   how else a person may say it (only for commands done in this app;
//           the rest goes to the assistant on the server)
//   act     the function in App.jsx that does it, given the match
//   fill    the words are only a start: put them in the box to be finished
//   plan    needs an open plan

export const GROUPS = ["Plan", "Explore", "Look", "Furnish", "Improve", "Cost", "Floors", "Chat"];

export const COMMANDS = [
  // --- Plan
  { group: "Plan", say: "Open a plan", hint: "DXF, image, PDF or IFC", act: "pickPlan",
    match: /^(?:open|upload|load|attach|new|choose|add)(?: an?| my| the| another)?(?: new)? (?:plan|blueprint|floor ?plan|file|drawing)$/ },
  { group: "Plan", say: "Open the example house", act: "example",
    match: /^(?:open|show|load|try|use)(?: me)?(?: the| an?)? (?:example|sample|demo)(?: house| plan)?$/ },
  { group: "Plan", say: "Show the 2D plan", plan: true, act: "view2d",
    match: /^(?:(?:show|open|see|switch to|go to|back to)(?: me)? )?(?:the )?(?:2d|floor ?plan|plan|drawing)(?: view| plan)?$/ },
  { group: "Plan", say: "Show the 3D model", plan: true, act: "view3d",
    match: /^(?:(?:show|open|see|switch to|go to|back to)(?: me)? )?(?:the |it in )?3d(?: view| model| house)?$/ },
  { group: "Plan", say: "Show the details", hint: "every room, door and window", plan: true, act: "viewDetails",
    match: /^(?:(?:show|open|see)(?: me)? )?(?:the )?details$/ },
  { group: "Plan", say: "Room 3 is the ", hint: "fix a name, a door, a stair", plan: true, fill: true },
  { group: "Plan", say: "Read the room names", hint: "from the image, about a minute", plan: true, act: "labels",
    match: /^(?:read|find|detect|get)(?: the)?(?: room)? (?:names|labels)(?: from .*)?$/ },
  { group: "Plan", say: "Review the plan", hint: "name rooms, flag doubtful parts", plan: true, act: "review",
    match: /^(?:ai )?(?:review|check)(?: (?:the|my|this) (?:plan|blueprint|result))?$/ },
  { group: "Plan", say: "Calibrate the scale", hint: "from a known length", plan: true, act: "calibrate",
    match: /^(?:calibrate|(?:calibrate|set|fix|correct)(?: the)? scale)$/ },
  { group: "Plan", say: "Scale is 50 pixels per metre", plan: true, fill: true, act: "ppm",
    match: /^(?:the |set )?(?:the )?scale(?: is| to| =)? ?(?<n>\d+(?:\.\d+)?) ?(?:px|pixels?)(?: ?\/ ?m| per met(?:er|re))?$/ },
  { group: "Plan", say: "Use the OpenCV engine", hint: "or YOLO, or auto: reads the image again", act: "engine",
    match: /^(?:use|try|switch to|read (?:it )?(?:again )?with)(?: the)? (?<engine>yolo|opencv|auto|automatic|trained)(?: (?:engine|model|reader))?$/ },
  { group: "Plan", say: "Drawing units are mm", hint: "for DXF files", fill: true, act: "units",
    match: /^(?:the )?(?:drawing )?units(?: are| is| =)? ?(?<unit>mm|cm|m|in|ft|millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|inch(?:es)?|feet)$/ },
  { group: "Plan", say: "Download the 3D file", plan: true, act: "download",
    match: /^(?:download|export|save)(?: the| my)? (?:3d|glb|(?:3d )?(?:file|model|glb)|house)(?: file| model)?$/ },
  { group: "Plan", say: "Reload the plan", plan: true, act: "reload", match: /^(?:reload|refresh)(?: the plan)?$/ },
  { group: "Plan", say: "Undo", hint: "the last change of any kind", plan: true },

  // --- Explore
  { group: "Explore", say: "Take me to the ", plan: true, fill: true },
  { group: "Explore", say: "How do I get to the ", plan: true, fill: true },
  { group: "Explore", say: "Where is the nearest exit", plan: true },
  { group: "Explore", say: "How big is the ", plan: true, fill: true },
  { group: "Explore", say: "What rooms are there", plan: true },
  { group: "Explore", say: "Describe the house", plan: true },
  { group: "Explore", say: "Tell me about the ", plan: true, fill: true },
  { group: "Explore", say: "Enter VR", hint: "with a headset", plan: true, act: "vr",
    match: /^(?:(?:enter|start|go (?:in)?to|open|use)(?: the)? )?(?:vr|virtual reality)(?: mode)?$/ },

  // --- Look
  { group: "Look", say: "Show the roof", plan: true },
  { group: "Look", say: "Hide the roof", plan: true },
  { group: "Look", say: "Make the roof flat", plan: true },
  { group: "Look", say: "Make the roof pitched", plan: true },
  { group: "Look", say: "Open the doors", plan: true },
  { group: "Look", say: "Close the doors", plan: true },
  { group: "Look", say: "Show the trees", plan: true },
  { group: "Look", say: "Hide the trees", plan: true },
  { group: "Look", say: "Textured walls", plan: true },
  { group: "Look", say: "Plain walls", plan: true },
  { group: "Look", say: "Top view", plan: true },
  { group: "Look", say: "Reset the view", plan: true },
  { group: "Look", say: "High quality", hint: "needs a graphics card", plan: true, act: "quality",
    match: /^(?:quality )?(?<q>high|best|standard|normal|low)(?: quality)?$/ },
  { group: "Look", say: "Standard quality", plan: true },

  // --- Furnish
  { group: "Furnish", say: "Show me sofas", hint: "or chairs, beds, rugs, lamps", plan: true },
  { group: "Furnish", say: "Put a sofa in the living room", plan: true, fill: true },
  { group: "Furnish", say: "Move it left 50 cm", hint: "left, right, up, down on the plan", plan: true, fill: true },
  { group: "Furnish", say: "Move it to the ", plan: true, fill: true },
  { group: "Furnish", say: "Push it against the wall", plan: true },
  { group: "Furnish", say: "Turn it 90 degrees", plan: true, fill: true },
  { group: "Furnish", say: "Replace it with a ", plan: true, fill: true },
  { group: "Furnish", say: "Copy it", plan: true },
  { group: "Furnish", say: "Remove it", plan: true },
  { group: "Furnish", say: "Add your own product", hint: "photo or .glb; or paste a link", plan: true, act: "pickProduct",
    match: /^(?:add|upload|attach)(?: an?| my| your)?(?: own)? (?:product|photo|3d file|tile|wallpaper|material)$/ },
  { group: "Furnish", say: "Use the wallpaper on the living room walls", hint: "your own materials", plan: true, fill: true },
  { group: "Furnish", say: "The sofa is 210 cm wide", hint: "correct a size", plan: true, fill: true },
  { group: "Furnish", say: "What furniture is there", plan: true },
  { group: "Furnish", say: "Remove all furniture", plan: true },
  { group: "Furnish", say: "Hide the furniture bar", plan: true, act: "bar",
    match: /^(?<v>show|hide|open|close)(?: the)? (?:furniture|catalogue)(?: bar| strip| list| shelf)$/ },
  { group: "Furnish", say: "Save the design", plan: true, act: "saveDesign",
    match: /^(?:save|download|export)(?: the| my)? (?:design|furniture|interior)$/ },
  { group: "Furnish", say: "Load a design", plan: true, act: "loadDesign",
    match: /^(?:load|open)(?: an?| the| my)?(?: saved)? design$/ },

  // --- Improve
  { group: "Improve", say: "Redesign: ", hint: "then your wish, like: a bigger kitchen and a second bathroom", plan: true, fill: true },
  { group: "Improve", say: "Show version 1", hint: "of a redesign, on the plan", plan: true, fill: true, act: "showVersion",
    match: /^(?:show(?: me)? |see |look at )?(?:the )?(?:version (?<n>\d+)|(?<nth>first|second|third) version)$/ },
  { group: "Improve", say: "Use version 1", hint: "makes it the plan; undo brings the old one back", plan: true, fill: true },
  { group: "Improve", say: "Suggest improvements", hint: "asks the model too; they pop up at the top left", plan: true, act: "suggest",
    match: /^(?:how (?:can|could|do|would) (?:i|we|you) improve|(?:suggest|recommend|give me|show me|any)(?: me)?(?: some| any| the)? (?:improvements?|ideas|changes|suggestions|a suggestion|something)|suggest(?:ions?)?|ideas|improve)\b.*$/ },
  { group: "Improve", say: "Accept the suggestion", hint: "or: accept 2", plan: true, act: "accept",
    match: /^(?:accept|apply|do)(?: it| that| this|(?: the| this)? (?:suggestion|idea|improvement))?(?: (?:number )?(?<n>\d+))?$/ },
  { group: "Improve", say: "Decline the suggestion", hint: "or: decline 2", plan: true, act: "decline",
    match: /^(?:decline|reject|skip|dismiss)(?: it| that| this|(?: the| this)? (?:suggestion|idea|improvement))?(?: (?:number )?(?<n>\d+))?$/ },
  { group: "Improve", say: "Accept all suggestions", plan: true, act: "acceptAll",
    match: /^(?:accept|apply) (?:all|everything|them)(?: (?:the )?(?:suggestions|ideas|improvements|assumptions|names))?$/ },
  { group: "Improve", say: "Decline all suggestions", plan: true, act: "declineAll",
    match: /^(?:decline|reject|skip|dismiss|hide) (?:all|everything|them|the suggestions)(?: (?:the )?(?:suggestions|ideas|improvements))?$/ },
  { group: "Improve", say: "Show suggestion 1", hint: "on the plan", plan: true, fill: true, act: "showIdea",
    match: /^show(?: me)? (?:the )?(?:idea|improvement|suggestion)(?: (?:number )?(?<n>\d+))?$/ },
  { group: "Improve", say: "Check the light and air", hint: "add: warm humid, north 30, latitude 10, accurate", plan: true, act: "light",
    match: /^(?:check|analy[sz]e|run|work out|test|calculate|do)(?: the)? (?:light|daylight|air|ventilation)\b(?<rest>.*)$/ },
  { group: "Improve", say: "Show the light map", plan: true, act: "lightMap",
    match: /^(?<v>show|hide)(?: me)?(?: the)? (?:day)?(?:light|air)(?: and air)?(?: map| table| colou?rs| overlay| arrows)?$/ },
  { group: "Improve", say: "Hide the light map", plan: true },
  { group: "Improve", say: "Which rooms are dark", plan: true },
  { group: "Improve", say: "How bright is the ", plan: true, fill: true },
  { group: "Improve", say: "Is the bedroom well ventilated", plan: true, fill: true },

  // --- Cost (Kerala)
  { group: "Cost", say: "Estimate the cost", hint: "to build it in Kerala; or just /estimate", plan: true },
  { group: "Cost", say: "Use my location", hint: "GPS: prices and wages of your district", plan: true, act: "gps",
    match: /^(?:(?:use|find|get|detect|share)(?: the| my)? (?:gps|(?:current )?location)|gps|(?:estimate|cost)(?: the cost)? (?:here|for my location|at my location|with gps))$/ },
  { group: "Cost", say: "The site is in ", hint: "a district or town in Kerala", plan: true, fill: true },
  { group: "Cost", say: "Transport is ", hint: "rupees in all, or: 5 trips at 4500", plan: true, fill: true },
  { group: "Cost", say: "Labour is ", hint: "450 per sq ft, or: 6 lakh", plan: true, fill: true },
  { group: "Cost", say: "Mason wage is ", hint: "a day; also helper, carpenter, plumber, electrician", plan: true, fill: true },
  { group: "Cost", say: "Cement is ", hint: "400 a bag; also steel, sand, metal, bricks, tiles, paint", plan: true, fill: true },
  { group: "Cost", say: "Basic finish", plan: true },
  { group: "Cost", say: "Standard finish", plan: true },
  { group: "Cost", say: "Premium finish", plan: true },
  { group: "Cost", say: "The walls are laterite", hint: "or blocks, bricks, AAC", plan: true, fill: true },
  { group: "Cost", say: "The builder's rate is ", hint: "2300 per sq ft, all in", plan: true, fill: true },
  { group: "Cost", say: "Show the cost table", hint: "every item and its source", plan: true, act: "costTable",
    match: /^(?:(?:show|open|see)(?: me)? )?(?:the )?(?:costs?|estimate) (?:table|details|breakdown|items)$/ },
  { group: "Cost", say: "Use the published prices", hint: "drops your own figures", plan: true },
  { group: "Cost", say: "Update the rates", hint: "reads the published pages again", plan: true },

  // --- Floors
  { group: "Floors", say: "Add a floor above", plan: true, act: "pickFloor",
    match: /^add(?: an?| another| the)?(?: new)? (?:floor|storey|level)(?: above| on top)?$/ },
  { group: "Floors", say: "Split into floors", hint: "several floors on one sheet", plan: true, act: "split",
    match: /^split(?: it| the plan| this)?(?: in ?to)?(?: separate)? (?:floors|storeys|levels)$/ },
  { group: "Floors", say: "Go upstairs", plan: true, act: "floor",
    match: /^(?:(?:go|show|open|take me)(?: me)?(?: to)? )?(?:the )?(?:(?<up>up(?:stairs)?|next floor)|(?<down>down(?:stairs)?)|(?<name>ground|first|second|third|top) floor|(?:floor|level|storey) (?<n>\d+))$/ },
  { group: "Floors", say: "Go downstairs", plan: true },
  { group: "Floors", say: "Show all floors", plan: true, act: "allFloors", match: /^(?:show )?(?:all|every)(?: the)? floors?$/ },
  { group: "Floors", say: "Floor height is 3 m", plan: true, fill: true, act: "floorHeight",
    match: /^(?:make |set )?(?:this |the )?(?:floor|storey|level)(?:'s)? height(?: is| to| =)? ?(?<n>\d+(?:\.\d+)?) ?(?:m|met(?:er|re)s?)?$/ },
  { group: "Floors", say: "Shift this floor right 20 cm", plan: true, fill: true, act: "shiftFloor",
    match: /^(?:shift|move|slide)(?: this| the)? (?:floor|storey|level) (?<dir>left|right|up|down) (?<n>\d+(?:\.\d+)?) ?(?<u>cm|m)$/ },

  // --- Chat
  { group: "Look", say: "Full screen", act: "fullOn",
    match: /^(?:(?:go |make it |switch to |enter |open )?(?:in )?full ?-?screen(?: mode| on)?|maximi[sz]e)$/ },
  { group: "Look", say: "Leave full screen", act: "fullOff", match: /^(?:(?:leave|exit|close|quit|stop) full ?-?screen(?: mode)?|full ?-?screen off)$/ },
  { group: "Chat", say: "Read replies aloud", act: "speakOn", match: /^(?:read|speak|say)(?: the| your)? (?:replies|answers)(?: aloud| out loud)?$/ },
  { group: "Chat", say: "Stop reading aloud", act: "speakOff", match: /^(?:stop (?:reading|speaking|talking)(?: aloud)?|be quiet|mute)$/ },
  { group: "Chat", say: "Status", hint: "language model, voice, light engine", act: "status", match: /^(?:status|is the (?:llm|ai|model) on)$/ },
  { group: "Chat", say: "Clear the chat", act: "clear", match: /^(?:clear|empty)(?: the)? chat$/ },
];

const HELP = /^(?:help|commands|menu|what can (?:you do|i (?:say|ask|do)))$/;
const POLITE = /^(?:(?:hey|ok|okay|hi)[ ,]+(?:copilot|assistant)?[ ,]*|please |(?:can|could|would|will) you (?:please )?|i (?:want|would like) to |let'?s |now )+/;

export function clean(text) {
  return text.toLowerCase().replace(/\s+/g, " ").trim().replace(/[ .!?]+$/, "").replace(POLITE, "").replace(/ please$/, "").trim();
}

// { act, groups } for a command done in the app; null: ask the server.
export function understand(text) {
  if (/^https?:\/\/\S+$/i.test(text.trim())) return { act: "link", groups: { url: text.trim() } };
  const t = clean(text);
  if (HELP.test(t)) return { act: "menu", groups: {} };
  for (const c of COMMANDS) {
    const m = c.match && c.match.exec(t);
    if (m) return { act: c.act, groups: m.groups || {}, plan: c.plan };
  }
  return null;
}

// Options for the light and air check, from "check the light for a warm humid climate, north 30".
export function lightOptions(rest) {
  const number = (re) => { const m = re.exec(rest); return m ? Number(m[1]) : null; };
  return {
    climate: /hot|dry/.test(rest) ? "hot_dry" : /humid|warm|kerala|coast/.test(rest) ? "warm_humid" : /cold/.test(rest) ? "cold" : "composite",
    engine: /formula|built/.test(rest) ? "builtin" : /radiance|ray/.test(rest) ? "radiance" : "auto",
    quality: /accurate|precise|slow/.test(rest) ? "accurate" : "fast",
    north_offset_deg: number(/north\D{0,8}(-?\d+(?:\.\d+)?)/),
    latitude: number(/latitude\D{0,6}(-?\d+(?:\.\d+)?)/),
  };
}

// Is this one of the commands to be finished, with something filled in? "transport is 2000"
export function begun(text) {
  const t = text.trim().toLowerCase();
  return COMMANDS.some((c) => {
    const stem = c.say.trim().toLowerCase().replace(/:$/, "");
    return c.fill && /[ ]$/.test(c.say) && t.startsWith(`${stem}`) && /^:?\s*[^\s:]/.test(t.slice(stem.length)) && /^[\s:]/.test(t.slice(stem.length));
  });
}

export function search(query) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  return COMMANDS.filter((c) => {
    const all = `${c.say} ${c.hint || ""} ${c.group}`.toLowerCase();
    return words.every((w) => all.includes(w));
  });
}
