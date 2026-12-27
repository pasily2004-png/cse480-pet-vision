import numpy as np, cv2, pytest
from scipy import ndimage, stats
from petvision import preprocess as P, knn, metrics, data
from petvision.features import colour, lbp, glcm, hog

RNG = np.random.default_rng(0)
GREY = RNG.integers(0, 256, (64, 64), dtype=np.uint8)
RGB = RNG.integers(0, 256, (64, 64, 3), dtype=np.uint8)

def test_median_matches_scipy():
    assert np.array_equal(P.median_filter(GREY, 3), ndimage.median_filter(GREY, 3, mode="mirror"))

def test_mean_filter_of_constant_is_constant():
    assert (P.mean_filter(np.full((9, 9), 7, np.uint8)) == 7).all()

def test_gaussian_kernel_sums_to_one():
    assert P.gaussian_kernel(5, 1.0).sum() == pytest.approx(1)

def test_equalise_and_stretch_widen_range():
    low = (GREY // 4 + 90).astype(np.uint8)
    for f in (P.equalise_channel, P.stretch_channel):
        assert np.ptp(f(low)) > 240
    flat = np.full((5, 5), 9, np.uint8)
    assert np.array_equal(P.equalise_channel(flat), flat)

def test_moments_match_scipy():
    x = GREY.astype(float)
    assert colour.moments(x) == pytest.approx([x.mean(), x.std(), stats.skew(x.ravel()), stats.kurtosis(x.ravel())])

def test_lbp_has_59_bins_and_normalised_histograms():
    f = lbp.lbp_features(GREY, grid=4)
    assert f.shape == (59 * 17,) and np.allclose(f.reshape(17, 59).sum(1), 1)
    assert len(f) == len(lbp.lbp_names())

def test_glcm_matches_skimage():
    ft = pytest.importorskip("skimage.feature")
    q = (GREY // 8).astype(np.uint8)
    ref = ft.graycomatrix(q, [1], [0], levels=32, symmetric=True, normed=True)
    mine = glcm.glcm(q.astype(np.int64), 0, 1, 32)
    assert np.allclose(mine, ref[:, :, 0, 0])
    s = dict(zip(glcm.STATS, glcm.glcm_stats(mine)))
    for k in ("contrast", "homogeneity", "energy", "correlation"):
        assert s[k] == pytest.approx(ft.graycoprops(ref, k)[0, 0])

def test_hog_vertical_edge_votes_horizontal_gradient():
    img = np.zeros((64, 64), np.uint8); img[:, 32:] = 255
    h = hog.cell_histograms(img, 16, 9).sum((0, 1))
    assert set(np.argsort(h)[-2:]) == {0, 8}           # gradient angle 0 is shared by the end bins
    assert len(hog.hog_features(GREY, 8)) == len(hog.hog_names(64, 8))
    assert len(hog.pooled_hog_features(GREY, 8)) == 144

@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_neighbours_match_brute_force(metric):
    a, q = RNG.normal(size=(50, 7)), RNG.normal(size=(11, 7))
    def d(x, y):
        return np.linalg.norm(x - y) if metric == "euclidean" else 1 - x @ y / np.linalg.norm(x) / np.linalg.norm(y)
    ref = np.array([np.argsort([d(x, y) for y in a])[:5] for x in q])
    assert np.array_equal(knn.neighbours(a, q, 5, metric, chunk=4), ref)

def test_vote_tie_goes_to_nearest():
    assert knn.vote(np.array([[2, 1, 1, 2, 0]]))[0] == 2
    assert knn.vote(np.array([[0, 1, 1]]))[0] == 1

def test_macro_f1():
    sk = pytest.importorskip("sklearn.metrics")
    y, p = RNG.integers(0, 4, 100), RNG.integers(0, 4, 100)
    assert metrics.macro_f1(y, p, 4) == pytest.approx(sk.f1_score(y, p, average="macro"))

def test_split_is_disjoint_stratified_and_repeatable():
    y = np.repeat(np.arange(5), 20)
    tr, va = data.stratified_split(y, 0.2, 42)
    assert not set(tr) & set(va) and len(tr) + len(va) == 100
    assert (np.bincount(y[va]) == 4).all()
    assert (tr, va) == data.stratified_split(y, 0.2, 42)
