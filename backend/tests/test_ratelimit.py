from pulse.serving.ratelimit import FixedWindow, client_ip


def test_fixed_window_blocks_after_limit_and_resets_next_window():
    w = FixedWindow(limit=2, window_s=60)
    assert w.hit("a", now=0) == 0
    assert w.hit("a", now=1) == 0
    assert w.hit("a", now=2) == 58  # blocked: seconds until the window ends
    assert w.hit("b", now=2) == 0  # other keys have their own budget
    assert w.hit("a", now=60) == 0


def test_zero_limit_disables():
    w = FixedWindow(limit=0, window_s=60)
    assert all(w.hit("a", now=0) == 0 for _ in range(1000))


def test_client_ip_counts_proxy_hops_from_the_right():
    # A client can prepend anything to X-Forwarded-For; only entries added by our proxies count.
    xff = "6.6.6.6, 1.2.3.4, 10.0.0.1"
    assert client_ip("10.0.0.9", xff, hops=0) == "10.0.0.9"
    assert client_ip("10.0.0.9", xff, hops=1) == "10.0.0.1"
    assert client_ip("10.0.0.9", xff, hops=2) == "1.2.3.4"
    assert client_ip("10.0.0.9", None, hops=1) == "10.0.0.9"
    assert client_ip("10.0.0.9", "1.2.3.4", hops=3) == "1.2.3.4"  # fewer entries than hops
