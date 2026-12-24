// Rooms have ids like room_3 inside the program; people read "room 3".
export const plain = (text, capital = false) =>
  typeof text === "string" ? text.replace(/\broom_(\d+)\b/g, capital ? "Room $1" : "room $1") : text;
