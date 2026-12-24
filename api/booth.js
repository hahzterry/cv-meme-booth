// Single Vercel Node.js Web Standard handler; no Python or persistent server.
import { handle } from "../server/handler.mjs";
export default { fetch: (request) => handle(request) };
