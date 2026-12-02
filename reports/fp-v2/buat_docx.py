"""Bangun Laporan FP v2 (.docx) dari naskah.md di atas template IJAIN.

Template: template/IJAIN_Template.docx (konversi Word dari IJAIN_Template.doc yang diberikan dosen).
Gaya paragraf template dipakai apa adanya (Heading 1/2/5, Body Text, bullet list, equation, table head,
figure, figure caption, references). Penomoran otomatis template dipertahankan; label "Fig."/"Table"
diganti "Gambar"/"Tabel" karena naskah berbahasa Indonesia.

Pakai (dari root proyek; python-docx tidak ditambahkan ke dependensi proyek):
  uv run --with python-docx python reports/fp-v2/buat_docx.py
Keluaran: reports/fp-v2/Laporan-FP-v2-Robby-Ulung-Pambudi.docx
"""
import copy
import re
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

FOLDER = Path(__file__).resolve().parent
TEMPLATE = FOLDER / "template" / "IJAIN_Template.docx"
NASKAH = FOLDER / "naskah.md"
KELUAR = FOLDER / "Laporan-FP-v2-Robby-Ulung-Pambudi.docx"

JUDUL = ("Perbaiki saat Melatih, Bukan Sesudahnya: Regularisasi Pelatihan versus Penyetelan Keputusan "
         "Pasca-Latih pada Klasifikasi Lesi Kulit Dermoskopi dengan Evaluasi Bebas Kebocoran")
PENULIS = "Robby Ulung Pambudi"
AFILIASI = "Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember, Surabaya 60111, Indonesia"
EMAIL = "robby.pambudi10@gmail.com"
FOOTER = "Robby Ulung Pambudi (Perbaiki saat melatih, bukan sesudahnya)"
KATA_KUNCI = ["Klasifikasi lesi kulit", "HAM10000", "Ketidakseimbangan kelas", "CutMix", "Kalibrasi"]
ABSTRAK = (
    "Banyak studi klasifikasi lesi kulit pada HAM10000 melaporkan akurasi di atas 95%, tetapi angka tersebut "
    "sering dihasilkan oleh protokol evaluasi yang bocor. Pada data yang sangat timpang, kinerja biasanya dikejar "
    "dengan menambah modul arsitektur atau dengan menyetel keputusan setelah pelatihan. Penelitian ini "
    "membandingkan tiga tuas perbaikan, yaitu modul arsitektur, penyetelan bias per kelas pasca-latih, dan "
    "regularisasi pelatihan, di bawah protokol yang bebas kebocoran. MobileNetV3-Large dilatih dengan "
    "logit-adjusted loss pada split StratifiedGroupKFold per lesi setelah 27 pasangan duplikat lintas lesion_id "
    "digabung. Hipotesis dibekukan sebelum setiap run konfirmasi dan diuji dengan corrected resampled t-test, "
    "koreksi Holm, dan ambang efek minimum 2 poin akurasi seimbang (BACC). Enam belas varian modul arsitektur "
    "tidak ada yang mengungguli baseline. Pada konfirmasi dengan 10 fold uji baru, CutMix dengan keputusan "
    "argmax menaikkan BACC dari 0,733 menjadi 0,765 (+3,18 poin; p_holm = 0,013) dan mengungguli baseline yang "
    "disetel biasnya (+2,46 poin; positif di 10/10 fold; p_holm = 0,015), sedangkan penyetelan bias justru "
    "menurunkan BACC model CutMix. Kurva loss validasi menunjukkan baseline menjadi terlalu percaya diri sejak "
    "sekitar epoch 5, sedangkan CutMix tidak (ECE 0,110 vs 0,027). Harga yang dibayar adalah F1 makro yang "
    "3,35 poin lebih rendah akibat turunnya presisi kelas minor. Pada data dermoskopi yang timpang, memperbaiki "
    "cara melatih lebih efektif daripada menambah modul atau menambal keputusan sesudah latih; uji eksternal "
    "masih diperlukan.")

M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" ' \
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


# ------------------------------------------------------------------ OMML (persamaan)
def mr(t, gaya=None):
    """Run matematika. gaya='p' = tegak (plain), None = miring bawaan Word untuk huruf Latin."""
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    rpr = '<m:rPr><m:sty m:val="p"/></m:rPr>' if gaya == "p" else ""
    return f'<m:r>{rpr}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{t}</m:t></m:r>'


def frac(a, b):
    return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"


def sub(a, b):
    return f"<m:sSub><m:e>{a}</m:e><m:sub>{b}</m:sub></m:sSub>"


def sup(a, b):
    return f"<m:sSup><m:e>{a}</m:e><m:sup>{b}</m:sup></m:sSup>"


def nary(bawah, atas, isi, chr_="∑"):
    return (f'<m:nary><m:naryPr><m:chr m:val="{chr_}"/></m:naryPr><m:sub>{bawah}</m:sub>'
            f"<m:sup>{atas}</m:sup><m:e>{isi}</m:e></m:nary>")


def kurung(isi, a="(", b=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{a}"/><m:endChr m:val="{b}"/></m:dPr><m:e>{isi}</m:e></m:d>'


def akar(isi):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{isi}</m:e></m:rad>'


def func(nama, isi):
    return f"<m:func><m:fName>{mr(nama, 'p')}</m:fName><m:e>{isi}</m:e></m:func>"


def limlow(nama, bawah):
    return f"<m:limLow><m:e>{mr(nama, 'p')}</m:e><m:lim>{bawah}</m:lim></m:limLow>"


PERSAMAAN = [
    # (1) logit-adjusted loss
    mr("ℒ") + mr("=−") + func("log", kurung(frac(
        func("exp", kurung(sub(mr("z"), mr("y")) + mr("+") + mr("τ", "p") + func("log", sub(mr("π", "p"), mr("y"))))),
        nary(mr("k"), "", func("exp", kurung(sub(mr("z"), mr("k")) + mr("+") + mr("τ", "p")
                                              + func("log", sub(mr("π", "p"), mr("k"))))))))) + mr(",  ") + mr("τ", "p") + mr("=1"),
    # (2) keputusan dengan bias
    mr("ŷ") + mr("=") + func("arg", limlow("max", mr("k")) + kurung(func("log", sub(mr("p"), mr("k"))) + mr("+")
                                                                       + sub(mr("b"), mr("k")))),
    # (3) BACC
    mr("BACC", "p") + mr("=") + frac(mr("1"), mr("K")) + nary(mr("k=1"), mr("K"), frac(
        sub(mr("TP", "p"), mr("k")), sub(mr("TP", "p"), mr("k")) + mr("+") + sub(mr("FN", "p"), mr("k")))),
    # (4) ECE
    mr("ECE", "p") + mr("=") + nary(mr("m=1"), mr("M"), frac(kurung(sub(mr("B"), mr("m")), "|", "|"), mr("n"))
                                    + kurung(mr("akurasi", "p") + kurung(sub(mr("B"), mr("m"))) + mr("−")
                                             + mr("keyakinan", "p") + kurung(sub(mr("B"), mr("m"))), "|", "|")),
    # (5) corrected resampled t-test
    mr("t") + mr("=") + frac('<m:acc><m:accPr><m:chr m:val="̅"/></m:accPr><m:e>' + mr("d") + "</m:e></m:acc>", akar(kurung(frac(mr("1"), mr("k")) + mr("+") + frac(
        sub(mr("n"), mr("uji", "p")), sub(mr("n"), mr("latih", "p")))) + sup(sub(mr("s"), mr("d")), mr("2")))),
]


# ------------------------------------------------------------------ teks inline
def isi_runs(par, teks, ukuran=None):
    """Markdown inline sederhana: **tebal**, *miring*, `kode`, $matematika$ (dirender teks miring)."""
    teks = teks.replace("\\hat{y}", "ŷ").replace("\\pi", "π").replace("\\tau", "τ")
    pola = re.compile(r"(\*\*\*.+?\*\*\*|\*\*.+?\*\*|\*[^*]+?\*|`[^`]+`|\$[^$]+\$)")
    for bag in pola.split(teks):
        if not bag:
            continue
        if bag.startswith("***"):
            r = par.add_run(bag[3:-3])
            r.bold = r.italic = True
            if ukuran:
                r.font.size = ukuran
            continue
        if bag.startswith("**"):
            # tebal yang boleh berisi miring
            for sb in re.split(r"(\*[^*]+?\*)", bag[2:-2]):
                if sb:
                    r = par.add_run(sb.strip("*") if sb.startswith("*") else sb)
                    r.bold, r.italic = True, sb.startswith("*") or None
                    if ukuran:
                        r.font.size = ukuran
            continue
        if bag.startswith("*"):
            r = par.add_run(bag[1:-1])
            r.italic = True
        elif bag.startswith("`"):
            r = par.add_run(bag[1:-1])
            r.font.name = "Courier New"
            r.font.size = Pt(9)
        elif bag.startswith("$"):
            m = re.fullmatch(r"\$(.+?)_(\w+)\$", bag)
            if m:
                r = par.add_run(m.group(1))
                r.italic = True
                r2 = par.add_run(m.group(2))
                r2.italic, r2.font.subscript = True, True
                if ukuran:
                    r.font.size = r2.font.size = ukuran
                continue
            r = par.add_run(bag[1:-1])
            r.italic = True
        else:
            r = par.add_run(bag)
        if ukuran:
            r.font.size = ukuran


# ------------------------------------------------------------------ pembangun
class Pembangun:
    def __init__(self, doc):
        self.doc = doc
        body = doc.element.body
        self.body = body
        self.sectpr = body.find(qn("w:sectPr"))
        P = doc.paragraphs
        cari = lambda gaya: next(p for p in P if p.style.name == gaya and p.text.strip())  # noqa: E731
        self.proto = {g: copy.deepcopy(cari(g)._p) for g in
                      ("Heading 1", "Heading 2", "Heading 5", "Body Text", "bullet list", "equation", "table head",
                       "figure caption", "references")}
        self.proto["figure"] = copy.deepcopy(next(p for p in P if p.style.name == "figure")._p)
        for e in self.proto.values():
            for anak in list(e):
                if anak.tag != qn("w:pPr"):
                    e.remove(anak)
        # Template memakai daftar bernomor berbeda per bab (mis. "3.%1."). Buat satu daftar baru
        # dari abstractNum 7 (%1. / %1.%2.) yang dimulai dari 1, dipakai semua Heading 1 dan 2.
        num = doc.part.numbering_part.element
        asal = next(a for a in num.findall(qn("w:abstractNum")) if a.get(qn("w:abstractNumId")) == "7")
        baru = copy.deepcopy(asal)
        baru.set(qn("w:abstractNumId"), "90")
        for tag in ("w:nsid", "w:tmpl", "w:styleLink", "w:numStyleLink"):
            for x in baru.findall(qn(tag)):
                baru.remove(x)
        for lvl in baru.findall(qn("w:lvl")):
            for x in lvl.findall(qn("w:pStyle")):
                lvl.remove(x)
            for x in lvl.findall(qn("w:start")):
                x.set(qn("w:val"), "1")
        num.findall(qn("w:num"))[0].addprevious(baru)
        num.append(parse_xml(f'<w:num {M} w:numId="50"><w:abstractNumId w:val="90"/></w:num>'))
        for gaya, lvl in (("Heading 1", 0), ("Heading 2", 1)):
            ppr = self.proto[gaya].find(qn("w:pPr"))
            for x in ppr.findall(qn("w:numPr")):
                ppr.remove(x)
            ppr.insert(1, parse_xml(f'<w:numPr {M}><w:ilvl w:val="{lvl}"/><w:numId w:val="50"/></w:numPr>'))

    def par(self, gaya, teks=None, ukuran=None):
        e = copy.deepcopy(self.proto[gaya])
        for a in list(e.attrib):
            if a.endswith("}paraId") or a.endswith("}textId"):
                del e.attrib[a]
        self.sectpr.addprevious(e)
        p = Paragraph(e, self.doc._body)
        if teks is not None:
            isi_runs(p, teks, ukuran)
            if "http" in teks:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        return p

    def bullet(self, teks, level=0):
        p = self.par("bullet list", teks)
        if level:
            ppr = p._p.get_or_add_pPr()
            ppr.append(parse_xml(f'<w:numPr {M}><w:ilvl w:val="1"/><w:numId w:val="1"/></w:numPr>'))
            p.paragraph_format.left_indent = Cm(1.6)
        return p

    def bernomor(self, nomor, teks):
        p = self.par("Body Text")
        p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.left_indent = Cm(0.6)
        isi_runs(p, f"{nomor})\u00a0{teks}")
        return p

    def persamaan(self, i):
        p = self.par("equation")
        p.add_run("\t")
        p._p.append(parse_xml(f"<m:oMath {M}>{PERSAMAAN[i - 1]}</m:oMath>"))
        p.add_run(f"\t({i})")

    def gambar(self, path, lebar_cm):
        p = self.par("figure")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(path), width=Cm(lebar_cm))

    def tabel(self, baris):
        kepala, isi = baris[0], baris[1:]
        t = self.doc.add_table(rows=len(baris), cols=len(kepala))
        self.sectpr.addprevious(t._tbl)
        tblpr = t._tbl.tblPr
        for x in tblpr.findall(qn("w:tblStyle")):
            tblpr.remove(x)
        polos = [[re.sub(r"[*`$]", "", c) for c in b] for b in baris]
        panjang = [max(len(b[j]) for b in polos[1:]) * 1.0 + max(len(w) for w in (polos[0][j].split() or [""])) * 0.5
                   for j in range(len(kepala))]
        lebar = [min(max(x, 9.0), 30.0) for x in panjang]
        total_tw = 8780
        lebar = [int(total_tw * x / sum(lebar)) for x in lebar]
        tblpr.append(parse_xml(f'<w:tblW {M} w:w="{sum(lebar)}" w:type="dxa"/>'))
        tblpr.append(parse_xml(f'<w:tblLayout {M} w:type="fixed"/>'))
        grid = t._tbl.tblGrid
        for gc, w in zip(grid.findall(qn("w:gridCol")), lebar):
            gc.set(qn("w:w"), str(w))
        for r in t.rows:
            for c, w in zip(r.cells, lebar):
                c.width = w * 635
        tblpr.append(parse_xml(
            f'<w:tblBorders {M}><w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/></w:tblBorders>'))
        tblpr.append(parse_xml(f'<w:jc {M} w:val="center"/>'))
        ukuran = Pt(8) if len(kepala) >= 7 else Pt(9)
        for i, sel in enumerate(baris):
            for j, teks in enumerate(sel):
                c = t.cell(i, j)
                p = c.paragraphs[0]
                p.style = self.doc.styles["table copy"]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                isi_runs(p, f"**{teks}**" if i == 0 and teks else teks, ukuran)
                if i == 0:
                    tcpr = c._tc.get_or_add_tcPr()
                    tcpr.append(parse_xml(f'<w:tcBorders {M}><w:bottom w:val="single" w:sz="6" w:space="0" '
                                          'w:color="000000"/></w:tcBorders>'))
                    tcpr.append(parse_xml(f'<w:shd {M} w:val="clear" w:color="auto" w:fill="F2F2F2"/>'))
            if i == 0:
                trpr = t.rows[0]._tr.get_or_add_trPr()
                trpr.append(parse_xml(f'<w:tblHeader {M}/>'))
        # jarak setelah tabel
        self.par("Body Text").paragraph_format.space_after = Pt(0)


def isi_kepala(doc):
    P = doc.paragraphs
    judul = next(p for p in P if p.style.name == "Title IJAIN" and p.text.strip())
    for r in judul.runs[1:]:
        r._r.getparent().remove(r._r)
    judul.runs[0].text = JUDUL

    pen = next(p for p in P if p.style.name == "Author")
    for r in list(pen.runs):
        r._r.getparent().remove(r._r)
    pen.add_run(PENULIS + " ")
    s = pen.add_run("a,1,*")
    s.font.superscript = True

    afil = [p for p in P if p.style.name == "AuthorAffiliation"]
    teks = [("a", " " + AFILIASI), ("1", " " + EMAIL + "*"), None, ("*", " corresponding author")]
    # afil[0]=afiliasi a, afil[1]=afiliasi b (dihapus), afil[2]=email, afil[3]=corresponding
    for p, isi in zip([afil[0], afil[2], afil[1], afil[3]], teks):
        if isi is None:
            p._p.getparent().remove(p._p)
            continue
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        a = p.add_run(isi[0])
        a.font.superscript = isi[0] != "*"
        p.add_run(isi[1])

    t = doc.tables[0]
    # sel abstrak (gabungan vertikal) = baris 1 kolom 2
    sel = t.cell(1, 2)
    ab = next(p for p in sel.paragraphs if p.style.name == "AbstractText" and p.text.strip())
    for r in list(ab.runs):
        r._r.getparent().remove(r._r)
    ab.add_run(ABSTRAK)
    judul_ab = t.cell(0, 2).paragraphs[0]
    for r in list(judul_ab.runs):
        r._r.getparent().remove(r._r)
    judul_ab.add_run("ABSTRACT")
    kw = [p for p in t.cell(2, 0).paragraphs if p.style.name == "Keyword"]
    for p, k in zip(kw[1:], KATA_KUNCI):
        for r in list(p.runs):
            r._r.getparent().remove(r._r)
        p.add_run(k)

    # footer (halaman genap/ganjil) & label penomoran caption
    for sec in doc.sections:
        for f in (sec.footer, sec.even_page_footer):
            for p in f.paragraphs:
                if "First Author" in p.text:
                    for r in p.runs[1:]:
                        r._r.getparent().remove(r._r)
                    p.runs[0].text = FOOTER
    num = doc.part.numbering_part.element
    for lv in num.iter(qn("w:lvlText")):
        v = lv.get(qn("w:val"))
        if v == "Fig. %1.":
            lv.set(qn("w:val"), "Gambar %1.")
        elif v == "Table %1. ":
            lv.set(qn("w:val"), "Tabel %1. ")


def hapus_isi_contoh(doc):
    """Buang semua isi contoh template dari Heading 1 pertama sampai sebelum sectPr."""
    body = doc.element.body
    mulai = next(p for p in doc.paragraphs if p.style.name == "Heading 1")._p
    hapus, aktif = [], False
    for e in list(body):
        if e is mulai:
            aktif = True
        if aktif and e.tag != qn("w:sectPr"):
            hapus.append(e)
    for e in hapus:
        body.remove(e)


def baca_tabel(baris):
    sel = [[c.strip() for c in b.strip().strip("|").split("|")] for b in baris]
    return [s for s in sel if not all(re.fullmatch(r":?-{3,}:?", c) for c in s)]


def bangun():
    doc = docx.Document(str(TEMPLATE))
    b = Pembangun(doc)
    isi_kepala(doc)
    hapus_isi_contoh(doc)

    teks = NASKAH.read_text(encoding="utf-8").splitlines()
    mulai = next(i for i, x in enumerate(teks) if x.startswith("## 1. Pendahuluan"))
    i, nomor_tabel_berikut = mulai, None
    lebar = {"gambar1": 15.5, "gambar2": 12.0, "gambar3": 15.5, "gambar4": 15.5, "gambar5": 13.0}
    while i < len(teks):
        x = teks[i].rstrip()
        if not x or x == "---":
            i += 1
            continue
        if x.startswith("## "):
            judul = re.sub(r"^\d+\.\s*", "", x[3:])
            if judul in ("Ucapan Terima Kasih",):
                # bagian opsional yang masih kosong: lewati sampai heading berikut
                i += 1
                while i < len(teks) and not teks[i].startswith("## "):
                    i += 1
                continue
            gaya = "Heading 1" if re.match(r"^\d+\.", x[3:]) else "Heading 5"
            b.par(gaya, judul)
        elif x.startswith("### "):
            b.par("Heading 2", re.sub(r"^\d+(\.\d+)*\s*", "", x[4:]))
        elif x.startswith("$$"):
            n = int(re.search(r"\\tag\{(\d+)\}", x + "".join(teks[i + 1:i + 3])).group(1))
            while not teks[i].rstrip().endswith("$$"):
                i += 1
            b.persamaan(n)
        elif x.startswith("!["):
            path = FOLDER / re.search(r"\((.+?)\)", x).group(1)
            b.gambar(path, lebar[path.stem.split("_")[0]])
            cap = teks[i + 1].strip()
            b.par("figure caption", re.sub(r"^\*\*Gambar \d+\.\*\*\s*", "", cap))
            i += 1
        elif re.match(r"^\*\*Tabel \d+\.\*\*", x):
            b.par("table head", re.sub(r"^\*\*Tabel \d+\.\*\*\s*", "", x))
        elif x.startswith("|"):
            blok = []
            while i < len(teks) and teks[i].startswith("|"):
                blok.append(teks[i])
                i += 1
            b.tabel(baca_tabel(blok))
            continue
        elif re.match(r"^\s{2,}- ", x):
            b.bullet(x.strip()[2:], level=1)
        elif x.startswith("- "):
            b.bullet(x[2:])
        elif re.match(r"^\d+\. ", x) and not re.match(r"^\[\d+\]", x):
            n, isi = x.split(". ", 1)
            b.bernomor(n, isi)
        elif re.match(r"^\[\d+\] ", x):
            b.par("references", re.sub(r"^\[\d+\]\s*", "", x))
        else:
            b.par("Body Text", x)
        i += 1

    doc.save(str(KELUAR))
    print("tersimpan", KELUAR)


if __name__ == "__main__":
    bangun()
