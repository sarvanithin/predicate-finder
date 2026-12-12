import { NextResponse, type NextRequest } from "next/server";
import { handleSearch } from "@/lib/handler";
import { getEngine } from "@/lib/load";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const MAX_BODY_BYTES = 4096;

function respond({ status, body }: ReturnType<typeof handleSearch>) {
  return NextResponse.json(body, { status, headers: { "Cache-Control": "no-store" } });
}

export async function GET(req: NextRequest) {
  const sp = req.nextUrl.searchParams;
  return respond(handleSearch(getEngine(), sp.get("q"), sp.get("k") ?? undefined));
}

export async function POST(req: NextRequest) {
  const text = await req.text();
  if (text.length > MAX_BODY_BYTES) return NextResponse.json({ error: "body too large" }, { status: 413 });
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    return NextResponse.json({ error: "body must be JSON" }, { status: 400 });
  }
  if (typeof body !== "object" || body === null) {
    return NextResponse.json({ error: "body must be a JSON object" }, { status: 400 });
  }
  const { q, k } = body as Record<string, unknown>;
  return respond(handleSearch(getEngine(), q, k));
}
