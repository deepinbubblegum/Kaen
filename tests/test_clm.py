import torch

from kaen.models.clm import ChunkLatentLM


def test_chunk_latent_training_is_the_elbo_and_eval_bound_is_exact_when_q_is_p():
    torch.manual_seed(0)
    m = ChunkLatentLM(4, dz=8, iw=16, vocab_size=64, d_model=32, n_layers=1, n_heads=2, n_kv_heads=1, max_seq_len=64)
    ids = torch.randint(0, 64, (2, 17))
    loss, _ = m(ids)  # training: rec + KL (beta 1, closed-form KL of one Gaussian)
    assert m.stats["kl"] >= 0 and torch.isclose(loss, m.stats["rec"] + m.stats["kl"])
    loss.backward()
    with torch.no_grad():  # q(z | x, h) = p(z | h) = N(0, 1): every importance weight is p(x | z, h)
        for lin in (m.mtp.prior, m.mtp.post_out):
            lin.weight.zero_()
            lin.bias.zero_()
        m.mtp.zin.weight.normal_()  # z moves the decoder, so the S samples differ
        m.eval()
        bound, _ = m(ids)
    assert abs(m.stats["kl"]) < 1e-6 and bound <= m.stats["rec"] + 1e-6  # Jensen: -log mean p <= mean -log p
    assert bound >= m.stats["rec"] - 0.5  # and not far below it (a log S slip would be ~0.7 per token)
