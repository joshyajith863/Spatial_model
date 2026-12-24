// npm test: what people type reaches the right function.
import assert from "node:assert/strict";
import test from "node:test";
import { COMMANDS, begun, lightOptions, understand } from "./commands.js";

const act = (text) => understand(text)?.act ?? "server";

test("every menu command with its own function is understood as it is written", () => {
  for (const c of COMMANDS) if (c.act) assert.equal(act(c.say), c.act, c.say);
});

test("menu commands for the server are not caught here", () => {
  const here = new Set(["Standard quality", "Hide the light map", "Go downstairs"]);
  for (const c of COMMANDS) if (!c.act && !here.has(c.say)) assert.equal(act(c.say), "server", c.say);
});

test("other ways to say it", () => {
  const cases = {
    "Can you please open a plan?": "pickPlan", "show me the demo": "example", "3d": "view3d", "plan": "view2d",
    "how can I improve this house?": "suggest", "suggest": "suggest", "suggest something": "suggest", "apply suggestion 2": "accept",
    "accept 3": "accept", "accept it": "accept", "decline": "decline", "accept all": "acceptAll", "show me the suggestion": "showIdea",
    "show version 2": "showVersion", "version 3": "showVersion", "show me the second version": "showVersion",
    "use version 2": "server", "redesign": "server", "a bigger kitchen and a second bathroom": "server", "make the kitchen bigger": "server",
    "analyse the daylight for a hot dry climate": "light", "ground floor": "floor", "floor 2": "floor",
    "https://shop.example/sofa": "link", "what can you do?": "menu", "download the model": "download",
    "use yolo": "engine", "fullscreen": "fullOn", "go full screen": "fullOn", "exit fullscreen": "fullOff", "gps": "gps", "use gps": "gps", "show the cost breakdown": "costTable", "VR": "vr", "hide the light map": "lightMap",
    // these belong to the server
    "take me to the kitchen": "server", "move the sofa to the bedroom": "server", "how big is the plan": "server",
    "put a floor lamp in the hall": "server", "show me sofas": "server", "undo": "server", "estimate": "server", "estimate the cost of the building": "server", "transport is 20000": "server", "premium finish": "server", "update the rates": "server",
    "open the doors": "server",
    "make the roof flat": "server", "room 2 is the kitchen": "server", "how bright is the kitchen": "server",
  };
  for (const [text, want] of Object.entries(cases)) assert.equal(act(text), want, text);
});

test("light and air options", () => {
  assert.deepEqual(lightOptions(" for a warm humid climate, north is 30, latitude 10.5, accurate"),
    { climate: "warm_humid", engine: "auto", quality: "accurate", north_offset_deg: 30, latitude: 10.5 });
  assert.equal(lightOptions("").climate, "composite");
});

test("a slash command that was filled in is sent, not looked up again", () => {
  for (const t of ["redesign a bigger kitchen", "Redesign: a second bathroom", "transport is 20000", "take me to the kitchen"]) assert.ok(begun(t), t);
  for (const t of ["redesign", "redesign: ", "estimate", "sofa", "", "transport is"]) assert.ok(!begun(t), t);
});
