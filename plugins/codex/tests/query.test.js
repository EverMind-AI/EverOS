import test from "node:test";
import assert from "node:assert/strict";
import { shouldRecall } from "../hooks/scripts/lib/query.js";

test("a question in a script without spaces is recalled, a short thanks is not", () => {
  // Thai, Lao, Khmer and Burmese: "which database did we choose yesterday".
  for (const question of [
    "เมื่อวานเราเลือกฐานข้อมูลอะไร",
    "ມື້ວານນີ້ພວກເຮົາເລືອກຖານຂໍ້ມູນອັນໃດ",
    "ម្សិលមិញយើងបានជ្រើសរើសមូលដ្ឋានទិន្នន័យអ្វី",
    "မနေ့ကဘယ်ဒေတာဘေ့စ်ကိုရွေးခဲ့သလဲ",
  ]) assert.equal(shouldRecall(question), true, question);
  assert.equal(shouldRecall("ครับ"), false);
  assert.equal(shouldRecall("ขอบคุณครับ"), false);
});
