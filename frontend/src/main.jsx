import React from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import "./styles.css";

// A fault while drawing must not leave an empty page.
class Safe extends React.Component {
  state = { error: null };
  static getDerivedStateFromError(error) { return { error }; }
  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="empty">
        <h2>Something went wrong on this page</h2>
        <p>{String(this.state.error.message || this.state.error)}</p>
        <div className="buttons">
          <button type="button" onClick={() => window.location.reload()}>Reload the page</button>
          <button type="button" onClick={() => window.location.assign(window.location.pathname)}>Start again</button>
        </div>
      </div>
    );
  }
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <Safe><App /></Safe>
  </React.StrictMode>,
);
