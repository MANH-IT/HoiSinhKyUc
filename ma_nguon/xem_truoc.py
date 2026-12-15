import base64

import cv2


def ma_hoa_xem_truoc(bgr_anh, chieu_rong_toi_da=1100):
    chieu_cao, chieu_rong = bgr_anh.shape[:2]
    xem_truoc = bgr_anh
    if chieu_rong > chieu_rong_toi_da:
        ti_le = chieu_rong_toi_da / chieu_rong
        xem_truoc = cv2.resize(
            bgr_anh,
            (chieu_rong_toi_da, max(1, int(chieu_cao * ti_le))),
            interpolation=cv2.INTER_AREA,
        )
    thanh_cong, da_ma_hoa = cv2.imencode(".png", xem_truoc)
    if not thanh_cong:
        raise RuntimeError("Khong ma hoa duoc anh xem truoc")
    return base64.b64encode(da_ma_hoa.tobytes()).decode("ascii")


def html_so_sanh(truoc_bgr, sau_bgr, chieu_rong_toi_da=900):
    truoc = ma_hoa_xem_truoc(truoc_bgr)
    sau = ma_hoa_xem_truoc(sau_bgr)
    chieu_cao, chieu_rong = truoc_bgr.shape[:2]
    chieu_cao_thanh_phan = min(
        760,
        max(320, int(chieu_rong_toi_da * chieu_cao / chieu_rong) + 42),
    )
    html = """
<style>
  .compare-wrap {
    position: relative;
    width: 100%;
    max-width: __MAX_WIDTH__px;
    margin: 0 auto;
    border-radius: 10px;
    overflow: hidden;
    background: #111;
  }
  .compare-wrap img {
    display: block;
    width: 100%;
    height: auto;
  }
  .compare-top {
    position: absolute;
    inset: 0;
    clip-path: inset(0 50% 0 0);
  }
  .compare-line {
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 2px;
    background: #fff;
    box-shadow: 0 0 8px rgba(0,0,0,.8);
    pointer-events: none;
  }
  .compare-label {
    position: absolute;
    top: 10px;
    padding: 4px 9px;
    border-radius: 999px;
    color: #fff;
    background: rgba(0,0,0,.55);
    font: 600 12px/1.2 system-ui, sans-serif;
  }
  .label-before { left: 10px; }
  .label-after { right: 10px; }
  .compare-slider {
    width: calc(100% - 24px);
    margin: 8px 12px 12px;
    accent-color: #2e7d32;
  }
</style>
<div class="compare-wrap">
  <img src="data:image/png;base64,__BEFORE__" alt="Anh goc">
  <img class="compare-top" id="compare-top"
       src="data:image/png;base64,__AFTER__" alt="Anh phuc che">
  <div class="compare-line" id="compare-line"></div>
  <span class="compare-label label-before">Gốc</span>
  <span class="compare-label label-after">Phục chế</span>
</div>
<input class="compare-slider" id="compare-range" type="range"
       min="0" max="100" value="50">
<script>
  const range = document.getElementById('compare-range');
  const top = document.getElementById('compare-top');
  const line = document.getElementById('compare-line');
  function updateCompare() {
    const value = Number(range.value);
    top.style.clipPath = `inset(0 ${100 - value}% 0 0)`;
    line.style.left = `${value}%`;
  }
  range.addEventListener('input', updateCompare);
  updateCompare();
</script>
"""
    html = (
        html.replace("__MAX_WIDTH__", str(chieu_rong_toi_da))
        .replace("__BEFORE__", truoc)
        .replace("__AFTER__", sau)
    )
    return html, chieu_cao_thanh_phan
