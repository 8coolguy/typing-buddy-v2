import { useEffect, useState } from "react";
import App from "./App";
import { LabelTool } from "./components/LabelTool";
import { KeyboardMapper } from "./components/KeyboardMapper";
import { ModelDemo } from "./components/ModelDemo";
import { AccountMenu } from "./components/AccountMenu";
import { Learn } from "./components/Learn";
import { applyFingerOverrides, loadMap } from "./lib/keyboardMap";

applyFingerOverrides(loadMap()); // expected fingers follow a custom keyboard map

const PAGES = { type: "Type", learn: "Learn", keyboard: "Keyboard", label: "Label", model: "Model" } as const;
type Page = keyof typeof PAGES;

function pageFromHash(): Page {
  const name = location.hash.replace(/^#\/?/, "");
  return name in PAGES ? (name as Page) : "type";
}

export default function Root() {
  const [page, setPage] = useState<Page>(pageFromHash);
  useEffect(() => {
    const onHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);
  return (
    <div className="app">
      <header className="top">
        <h1>Typing Buddy <span>v2</span></h1>
        <nav className="tabs">
          {(Object.keys(PAGES) as Page[]).map((p) => (
            <a key={p} href={p === "type" ? "#/" : `#/${p}`} className={p === page ? "active" : ""}>
              {PAGES[p]}
            </a>
          ))}
        </nav>
        <AccountMenu />
      </header>
      {page === "type" ? <App /> : page === "learn" ? <Learn /> : page === "keyboard" ? <KeyboardMapper /> : page === "label" ? <LabelTool /> : <ModelDemo />}
    </div>
  );
}
