import torch
import torch.nn.functional as F

from kaen.models.mdlm import MaskedDiffusionLM

V = 64


def tiny(**kw):
    torch.manual_seed(0)
    return MaskedDiffusionLM(V, 32, 2, 4, 2, max_seq_len=64, qk_norm=True, value_residual=True, **kw)


def test_loss_is_the_weighted_masked_ce_and_reaches_every_param():
    model, ids = tiny(), torch.randint(0, V, (3, 12), generator=torch.Generator().manual_seed(1))
    t = torch.tensor([0.25, 0.5, 1.0])
    loss, _ = model(ids, t, torch.Generator().manual_seed(2))
    masked = torch.rand(3, 12, generator=torch.Generator().manual_seed(2)) < t[:, None]  # the same draw
    assert masked[2].all()  # t = 1: every token masked
    ce = F.cross_entropy(model.lm_head(model.hidden(ids, masked)).float().transpose(1, 2), ids, reduction="none")
    torch.testing.assert_close(loss, (ce * masked / t[:, None]).sum() / ids.numel())
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_attention_is_bidirectional_and_a_masked_token_hides_its_id():
    model, ids = tiny().eval(), torch.randint(0, V, (1, 10), generator=torch.Generator().manual_seed(3))
    masked = torch.zeros(1, 10, dtype=torch.bool)
    masked[0, 4] = True
    with torch.no_grad():
        h = model.hidden(ids, masked)
        later = ids.clone()
        later[0, 9] = (ids[0, 9] + 1) % V  # a later unmasked token moves position 0 (AR would not)
        assert not torch.allclose(model.hidden(later, masked)[0, 0], h[0, 0])
        hidden_id = ids.clone()
        hidden_id[0, 4] = (ids[0, 4] + 1) % V  # the masked token's own id changes nothing
        torch.testing.assert_close(model.hidden(hidden_id, masked), h)


def test_nelbo_is_repeatable_and_close_to_uniform_at_init():
    model, ids = tiny().eval(), torch.randint(0, V, (4, 16), generator=torch.Generator().manual_seed(4))
    a, b = model.nelbo(ids, k=8, seed=5), model.nelbo(ids, k=8, seed=5)
    assert torch.equal(a, b)
    assert abs(a.item() / 4 - torch.log(torch.tensor(float(V))).item()) < 0.2  # random init: ~log V per token
