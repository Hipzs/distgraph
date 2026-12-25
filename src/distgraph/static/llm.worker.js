// Fait tourner le modèle de l'assistant hors de la page, pour qu'elle reste fluide.
import { WebWorkerMLCEngineHandler } from "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/+esm";
const handler = new WebWorkerMLCEngineHandler();
onmessage = e => handler.onmessage(e);
