// Koyori-TTS Nano の合成部分を、音素ごとの長さを指定して呼ぶ。
//
// 公開の関数（renderControlled）は無音の長さを指定できず、速さも 2 倍までなので使わない。
// 取得したソースは変えず、ここに取り込んで中の関数（a34::encode と synth）を直接呼ぶ。
// 静的な領域を使うので、同時に呼べるのは 1 つだけ（Rust 側で排他する）。
#include "koyori.cpp"

namespace {
// 偽を返すと、そこで合成をやめる。
using Callback = bool (*)(void*, const int16_t*, int);
Callback callback = nullptr;
void* user = nullptr;

bool push(const int16_t* pcm, int n) { return callback(user, pcm, n); }

// koyori::renderImpl（Apache-2.0）の準備を写したもの。詳しくは NOTICE.md。
void prepareTables() {
  static bool ready = false;
  if (ready) return;
  initReal();
  packed = true;
  for (int k = 0; k < 257; k++) {
    ix[k] = a34::bandIndex[k];
    w[k] = a34::bandWeight[k];
  }
  for (int k = 0; k < 256; k++) win[k] = .5f - .5f * cosf(k * tau / 256);
  ready = true;
}
}  // namespace

extern "C" {
int momo_koyori_max_phones() { return koyori::maxPhones; }

// rows は音素 1 つにつき 18 列。1 列目は音素の番号、残りは位置。
// frames は音素ごとの長さ（1 フレーム = 128 標本）。0 はモデルが決め、決めた長さを書き戻す。
int momo_koyori_render(const float* rows, int* frames, int n, float speed, float pitch, Callback f,
                       void* context) {
  if (n < 1 || n > koyori::maxPhones) return 0;
  prepareTables();
  for (int i = 0; i < n; i++) {
    const float id = rows[i * 18];
    if (!(id >= 0 && id < 37)) return 0;
    // 学習時の番号に合わせる（無声の i・u は有声と同じ番号）。
    a34::input[i][0] = id == 0 ? 15 : id == 2 ? 33 : id;
    for (int j = 1; j < 18; j++) a34::input[i][j] = rows[i * 18 + j];
  }
  if (a34::encode(n, speed) <= 0) return 0;
  int total = 0;
  for (int i = 0; i < n; i++) {
    if (frames[i] > 0) a34::duration[i] = frames[i];
    frames[i] = a34::duration[i];
    total += frames[i];
  }
  callback = f;
  user = context;
  koyori::Controls controls;
  controls.pitch = pitch;
  const bool ok = synth(total, push, controls);
  callback = nullptr;
  return ok;
}
}
