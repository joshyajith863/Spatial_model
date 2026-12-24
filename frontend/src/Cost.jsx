// The building cost: a short table in the chat, and every item in its own view.
const rupees = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 0 });
const price = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 2 });
const amount = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 1 });
const FROM = { yours: "your price", district: "district", state: "Kerala average" };

export function CostCard({ cost }) {
  const rows = [["Labour", cost.labour.cost], ["Materials", cost.materials.cost], ["Fittings, services, contractor", cost.other.cost]];
  if (cost.transport.cost) rows.push(["Transport", cost.transport.cost]);
  return (
    <table className="cost-card">
      <tbody>{rows.map(([name, value]) => <tr key={name}><th scope="row">{name}</th><td>{rupees.format(value)}</td></tr>)}</tbody>
      <tfoot><tr><th scope="row">Total</th><td>{rupees.format(cost.total)}</td></tr></tfoot>
    </table>
  );
}

// `onFill` puts the start of a sentence in the chat box, for the person to finish.
export function CostView({ cost, onFill }) {
  const { settings } = cost;
  const change = (words) => <button type="button" className="link" onClick={() => onFill(words)}>change</button>;
  const spoken = { block: "Blocks are ", laterite: "Laterite is ", brick: "Bricks are ", aac: "AAC blocks are ", cement: "Cement is ", steel: "Steel is ",
                   sand: "M-sand is ", aggregate: "20 mm metal is ", paint: "Paint is ", wall_tile: "Wall tiles are ", vitrified: "Vitrified tiles are ",
                   ceramic: "Ceramic tiles are ", granite: "Granite is " };
  return (
    <div className="details cost">
      <p className="cost-total"><b>{rupees.format(cost.total)}</b>{" "}
        {cost.low !== cost.high && <span>likely {rupees.format(cost.low)} to {rupees.format(cost.high)}</span>}</p>
      <p>{amount.format(cost.area_sqft)} sq ft built up{cost.floors > 1 ? ` on ${cost.floors} floors` : ""}, {rupees.format(cost.per_sqft)} per sq ft.
        {" "}Finish: {settings.finish} {change("Premium finish")}. Site: {settings.near && settings.near !== cost.place ? `${settings.near}, ` : ""}{cost.place} {change("The site is in ")}.</p>
      <p className="cost-note">{cost.vary}</p>
      {cost.warnings.map((w) => <p key={w} className="cost-note">{w}</p>)}

      <h3>Labour {change("Labour is ")}</h3>
      <div className="scroll">
        <table>
          <thead><tr><th>Work</th><th className="num">Cost</th></tr></thead>
          <tbody>{cost.labour.trades.map((t) => <tr key={t.key}><td>{t.name}</td><td className="num">{rupees.format(t.cost)}</td></tr>)}</tbody>
          <tfoot><tr><th scope="row">Labour, {rupees.format(cost.labour.per_sqft)} per sq ft{cost.labour.from === "yours" ? " (your figure)" : ""}</th><td className="num">{rupees.format(cost.labour.cost)}</td></tr></tfoot>
        </table>
      </div>
      <p className="hint">Daily wages: {cost.labour.wages.map((w) => `${w.name.toLowerCase()} ${rupees.format(w.price)}${w.from === "yours" ? " (yours)" : ""}`).join(", ")}.</p>

      <h3>Materials</h3>
      <div className="scroll">
        <table>
          <thead><tr><th>Material</th><th className="num">Amount</th><th className="num">Price</th><th>Price from</th><th className="num">Cost</th><th><span className="sr">Change</span></th></tr></thead>
          <tbody>
            {cost.materials.items.map((m) => (
              <tr key={m.name}>
                <td>{m.name}</td><td className="num">{amount.format(m.amount)} {m.unit}</td><td className="num">{price.format(m.price)}</td>
                <td>{FROM[m.from]}</td><td className="num">{rupees.format(m.cost)}</td><td>{change(spoken[m.key])}</td>
              </tr>
            ))}
          </tbody>
          <tfoot><tr><th scope="row" colSpan={4}>Materials</th><td className="num">{rupees.format(cost.materials.cost)}</td><td /></tr></tfoot>
        </table>
      </div>

      <h3>The rest</h3>
      <div className="scroll">
        <table>
          <thead><tr><th>Item</th><th className="num">Cost</th></tr></thead>
          <tbody>
            {cost.other.items.map((o) => <tr key={o.name}><td>{o.name}</td><td className="num">{rupees.format(o.cost)}</td></tr>)}
            <tr><td>Extra transport {change("Transport is ")}</td><td className="num">{cost.transport.given ? rupees.format(cost.transport.cost) : "not given"}</td></tr>
          </tbody>
        </table>
      </div>

      <h3>What this is based on</h3>
      <p>An early estimate, not a quotation. {cost.excluded}</p>
      <p>Walls and floors are measured on the plan; other quantities follow rules of thumb per sq ft. The rate per sq ft and the labour are averages of
        builders' guides; wages and prices are the government's, by district. Read on {cost.read_on}. {change("Update the rates")}</p>
      <ul>{cost.sources.map((s) => <li key={s.url}><a href={s.url} target="_blank" rel="noreferrer">{s.name}</a> ({s.date}): {s.used_for}</li>)}</ul>
    </div>
  );
}
