const PATHS = {
  send: "M12 19V5M6 11l6-6 6 6",
  mic: "M12 15a3 3 0 0 0 3-3V6a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3ZM6 11a6 6 0 0 0 12 0M12 17v4",
  attach: "M12 5v14M5 12h14",
  menu: "M4 7h16M4 12h16M4 17h10",
  close: "M6 6l12 12M18 6 6 18",
  left: "M14 6l-6 6 6 6",
  right: "M10 6l6 6-6 6",
  up: "M6 14l6-6 6 6",
  down: "M6 10l6 6 6-6",
  full: "M9 4H4v5M15 4h5v5M9 20H4v-5M15 20h5v-5",
  unfull: "M4 9h5V4M20 9h-5V4M4 15h5v5M20 15h-5v5",
  sofa: "M5 11V8a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v3M3 12.5a1.5 1.5 0 0 1 3 0V14h12v-1.5a1.5 1.5 0 0 1 3 0V18H3v-5.5ZM5 18v1.5M19 18v1.5",
};

export default function Icon({ name, size = 20 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8"
         strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={PATHS[name]} /></svg>
  );
}

// The only sign that something is being worked on.
export const Ring = ({ size = 20 }) => (
  <span className="ring" role="status" aria-label="Busy" style={{ width: size, height: size }} />
);
