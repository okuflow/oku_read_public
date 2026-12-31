#pragma once

#include "word_spaces.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <locale.h>
#include <wctype.h>
#endif

namespace okuread::gpu_ocr {

// What WordSpaces needs to know about a dictionary entry.
inline WordSpaces::Kind character_kind(std::string_view s) {
    using Kind = WordSpaces::Kind;
#ifdef _WIN32
    wchar_t ch{};
    WORD type{};
    if (s.empty() || MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),static_cast<int>(s.size()),&ch,1)!=1 ||
        !GetStringTypeW(CT_CTYPE1,&ch,1,&type)) return Kind::other;
    return type & C1_DIGIT ? Kind::digit : type & C1_UPPER ? Kind::capital : type & C1_ALPHA ? Kind::letter : Kind::other;
#else
    // The process locale decides nothing here. Without this one, only ASCII counts.
    static const locale_t utf8 = newlocale(LC_CTYPE_MASK,"C.UTF-8",nullptr);
    const auto byte = [&](std::size_t i) { return static_cast<unsigned char>(s[i]); };
    const wint_t ch = s.size()==1 ? byte(0) : s.size()==2 ? (byte(0)&31u)<<6 | (byte(1)&63u) :
                      s.size()==3 ? (byte(0)&15u)<<12 | (byte(1)&63u)<<6 | (byte(2)&63u) : 0;
    if (!utf8) return ch>='0' && ch<='9' ? Kind::digit : ch>='A' && ch<='Z' ? Kind::capital :
                      ch>='a' && ch<='z' ? Kind::letter : Kind::other;
    return iswdigit_l(ch,utf8) ? Kind::digit : iswupper_l(ch,utf8) ? Kind::capital :
           iswalpha_l(ch,utf8) ? Kind::letter : Kind::other;
#endif
}

} // namespace okuread::gpu_ocr
