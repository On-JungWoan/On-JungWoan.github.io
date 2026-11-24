#!/usr/bin/env node
// Encrypt the private wallet (_wallet/) into projects/egypt_trip/wallet/vault.bin.
// The same password unlocks the trip page (/projects/egypt_trip/) and its wallet.
//
//   WALLET_PASSWORD=... node scripts/wallet/build.mjs            # or: make wallet
//   node scripts/wallet/build.mjs --source <dir> --new-salt
//
// _wallet/ is gitignored and never published. Only the AES-256-GCM ciphertext
// goes to the site. Format of vault.bin:
//   "WLT1" | uint32 BE PBKDF2 iterations | 16-byte salt | 12-byte IV | ciphertext+tag
// The salt is kept between builds so items added on a phone (encrypted with
// the same key) keep opening after a rebuild. Pass --new-salt after changing
// the password.

import { readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";
import { webcrypto as crypto } from "node:crypto";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const OUT = path.join(ROOT, "projects", "egypt_trip", "wallet", "vault.bin");
const ITERATIONS = 600000;
const MAGIC = "WLT1";
const MIME = { ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".pdf": "application/pdf" };

function arg(name) {
  const i = process.argv.indexOf(name);
  return i > -1 ? process.argv[i + 1] : undefined;
}

async function askPassword() {
  if (process.env.WALLET_PASSWORD) return process.env.WALLET_PASSWORD;
  if (!process.stdin.isTTY) throw new Error("WALLET_PASSWORD가 없습니다.");
  process.stdout.write("지갑 비밀번호: ");
  process.stdin.setRawMode(true);
  process.stdin.resume();
  return new Promise((resolve) => {
    let value = "";
    process.stdin.on("data", (chunk) => {
      for (const ch of chunk.toString("utf8")) {
        if (ch === "\r" || ch === "\n") {
          process.stdin.setRawMode(false);
          process.stdin.pause();
          process.stdout.write("\n");
          resolve(value);
          return;
        }
        if (ch === "\u0003") process.exit(130);
        if (ch === "\u007f") value = value.slice(0, -1);
        else value += ch;
      }
    });
  });
}

async function dataUrl(source, rel) {
  const file = path.join(source, rel);
  const mime = MIME[path.extname(file).toLowerCase()];
  if (!mime) throw new Error(`지원하지 않는 파일 형식: ${rel}`);
  const bytes = await readFile(file);
  return `data:${mime};base64,${bytes.toString("base64")}`;
}

async function main() {
  const source = path.resolve(arg("--source") || path.join(ROOT, "_wallet"));
  const manifest = JSON.parse(await readFile(path.join(source, "wallet.json"), "utf8"));

  for (const item of manifest.items) {
    if (item.code && item.code.file) {
      item.code.src = await dataUrl(source, item.code.file);
      delete item.code.file;
    }
    for (const page of item.pages || []) {
      page.src = await dataUrl(source, page.file);
      delete page.file;
    }
    for (const doc of item.files || []) {
      doc.src = await dataUrl(source, doc.file);
      if (!doc.name) doc.name = path.basename(doc.file);
      delete doc.file;
    }
  }
  manifest.updated = new Date().toISOString();

  const password = await askPassword();
  if (!password) throw new Error("비밀번호가 비어 있습니다.");

  let salt = crypto.getRandomValues(new Uint8Array(16));
  let iterations = ITERATIONS;
  if (!process.argv.includes("--new-salt") && existsSync(OUT)) {
    const old = await readFile(OUT);
    if (old.subarray(0, 4).toString("latin1") === MAGIC) {
      iterations = old.readUInt32BE(4);
      salt = new Uint8Array(old.subarray(8, 24));
    }
  }
  const iv = crypto.getRandomValues(new Uint8Array(12));

  const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(password), "PBKDF2", false, ["deriveKey"]);
  const key = await crypto.subtle.deriveKey(
    { name: "PBKDF2", salt, iterations, hash: "SHA-256" },
    base,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt"]
  );
  const plain = new TextEncoder().encode(JSON.stringify(manifest));
  const cipher = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv }, key, plain));

  const header = Buffer.alloc(8);
  header.write(MAGIC, 0, "latin1");
  header.writeUInt32BE(iterations, 4);
  await writeFile(OUT, Buffer.concat([header, Buffer.from(salt), Buffer.from(iv), Buffer.from(cipher)]));

  const kb = Math.round((8 + 16 + 12 + cipher.length) / 1024);
  console.log(`projects/egypt_trip/wallet/vault.bin ${kb} KB · 항목 ${manifest.items.length}개 · 예약번호 묶음 ${(manifest.refs || []).length}개`);
}

main().catch((error) => {
  console.error(error.message || error);
  process.exit(1);
});
