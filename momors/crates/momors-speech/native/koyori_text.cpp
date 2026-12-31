// Koyori-TTS Nano の前半から、アクセントの推定・英語の読み・番号の表だけを借りる。
// 取得したソースは変えず、ここに取り込んで中の関数を直接呼ぶ。
#include "frontend/reading.cpp"

#include <cstdio>

namespace {
int copy(char* to, int size, const std::string& from) {
  return std::snprintf(to, size_t(size), "%s", from.c_str()) < size;
}
}  // namespace

extern "C" {
// ids は拍の番号（1 は休止、2 は疑問）。scores は 1 拍につき 4 つ（下がる・切れ目・以下は使わない）。
int momo_koyori_estimate(const int* ids, int n, float* scores) {
  for (int i = 0; i < n; i++)
    if (ids[i] < 1 || ids[i] >= int(sizeof reading::moras / sizeof *reading::moras)) return 0;
  std::unique_ptr<reading::Row[]> work(new (std::nothrow) reading::Row[2 * size_t(n)]);
  if (!work) return 0;
  reading::predict(ids, n, reinterpret_cast<float(*)[4]>(scores), work.get(), work.get() + n);
  return 1;
}

// 音素の番号。無ければ -1。
int momo_koyori_phone(const char* phone) {
  for (int i = 0; i < 37; i++)
    if (!std::strcmp(reading::phones[i], phone)) return i;
  return -1;
}

// 英語のつづりの読み。辞書に無ければ 1 字ずつ読む。
int momo_koyori_english(const char* word, char* kana, int size) {
  return copy(kana, size, reading::english(word, false));
}

// 拍の番号の仮名と音素を「仮名,子音,母音」で書く（表が同じことを確かめるテスト用）。
int momo_koyori_mora(int id, char* text, int size) {
  if (id < 0 || id >= int(sizeof reading::moras / sizeof *reading::moras)) return 0;
  std::string kana;
  for (auto c = reading::moras[id].key; *c; c++) kana += reading::utf(*c);
  return copy(text, size, kana + "," + reading::moras[id].c + "," + reading::moras[id].v);
}

// 元の前半が作る 18 列（同じ値になることを確かめるテスト用）。rows は 112 音素分。
int momo_koyori_reference(const char* text, float* rows, char* accent, int size) {
  std::string kana, phones, error, marks;
  const int n = reading::convertRaw(text, rows, kana, phones, error, &marks);
  return copy(accent, size, n ? marks : error) ? n : 0;
}
}
