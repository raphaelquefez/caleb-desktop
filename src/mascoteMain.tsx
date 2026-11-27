import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { MascoteWindow } from "./components/MascoteWindow";
import "./styles/mascote.css";

createRoot(document.getElementById("mascote-root") as HTMLElement).render(
  <StrictMode>
    <MascoteWindow />
  </StrictMode>
);
