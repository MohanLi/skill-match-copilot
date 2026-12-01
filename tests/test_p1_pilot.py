import itertools
import subprocess
import sys

import pytest
import torch

from src.p1_extract.pilot_crf import BioCRF, DualTagger
from src.p1_extract.pilot_data import DATA, ROLES, load_train, make_split, read_manifest, select_rows
from src.p1_extract.pilot_deberta import align_layers


def legal(seq):
    return seq[0] != 2 and all(not (a == 0 and b == 2) for a, b in zip(seq,seq[1:]))


def test_redirected_pilot_log_exposes_text_stream_methods(tmp_path, monkeypatch):
    from contextlib import redirect_stdout
    from io import StringIO

    from scripts.p1_pilot import Tee

    log = StringIO()
    path = tmp_path / "terminal.txt"
    with path.open("w", encoding="utf-8", newline="\n") as terminal:
        monkeypatch.setattr(terminal, "isatty", lambda: True)
        with redirect_stdout(Tee(terminal, log)):
            assert sys.stdout.isatty() is False
            assert sys.stdout.fileno() == terminal.fileno()
            assert sys.stdout.encoding == terminal.encoding
            assert sys.stdout.writable()
            assert sys.stdout.write("loading") == 7
            sys.stdout.writelines([" model", "\n"])
            print("ready", flush=True)
            assert path.read_text(encoding="utf-8") == log.getvalue() == "loading model\nready\n"


@pytest.mark.parametrize("seed", [11, 92, 251])
def test_crf_matches_brute_force_and_padded_gold(seed):
    rng=torch.Generator().manual_seed(seed)
    crf=BioCRF().double()
    with torch.no_grad():
        for p in crf.parameters():
            p.copy_(torch.randn(p.shape,generator=rng))
    e=torch.randn(4,4,3,generator=rng,dtype=torch.double,requires_grad=True)
    mask=torch.arange(4)[None,:] < torch.arange(1,5)[:,None]
    tags=torch.tensor([[1,0,0,0],[1,2,0,0],[0,1,1,0],[1,2,2,0]])
    paths=crf.decode(e,mask)
    losses=[]
    for i,path in enumerate(paths):
        pathscores={}
        for seq in itertools.product(range(3),repeat=i+1):
            if legal(seq):
                edges=sum((crf.transitions[a,b] for a,b in zip(seq,seq[1:])),start=0)
                pathscores[seq]=crf.start[seq[0]]+crf.end[seq[-1]]+edges+sum(e[i,j,x] for j,x in enumerate(seq))
        partition=torch.logsumexp(torch.stack(list(pathscores.values())),0)
        assert torch.allclose(crf.log_partition(e,mask)[i],partition)
        assert legal(path) and tuple(path)==max(pathscores,key=lambda x:pathscores[x].item())
        losses.append(partition-pathscores[tuple(tags[i,:i+1].tolist())])
    loss=crf.nll(e,tags,mask)
    assert torch.allclose(loss,torch.stack(losses).mean())
    loss.backward()
    assert torch.isfinite(e.grad).all() and all(torch.isfinite(p.grad).all() for p in crf.parameters())


def test_parallel_first_subtoken_labels():
    row=dict(sid="train-0",tags_skill=["B","I","O"],tags_knowledge=["O","B","I"])
    assert align_layers(row,[None,0,0,1,2,2,None]) == ([1,3,4],[[1,0],[2,1],[0,2]])
    assert align_layers(row,[None,0,0,1,None]) == ([1,3],[[1,0],[2,1]])


@pytest.mark.parametrize("name", ["dev.json","test.json","results/p1/preds/example_dev.jsonl",
                                  "results/p1/test_logits/arbitrary.npz"])
def test_pilot_io_guard_in_fresh_process(name,tmp_path):
    code="from src.p1_extract.pilot_data import install_guard; install_guard(); open("+repr(str(tmp_path/name)) + ")"
    proc=subprocess.run([sys.executable,"-B","-c",code],capture_output=True,text=True)
    assert proc.returncode!=0 and "Official evaluation data are sealed" in proc.stderr


def test_guard_allows_sklearn_validation_module_and_seqeval_import(tmp_path):
    cache = tmp_path / "sklearn" / "utils" / "__pycache__" / "validation.cpython-313.pyc"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"fixture")
    code = ("from src.p1_extract.pilot_data import install_guard; install_guard(); "
            f"assert open({str(cache)!r}, 'rb').read() == b'fixture'; "
            "from seqeval.metrics import f1_score; assert f1_score([['B-X']], [['B-X']]) == 1")
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


def test_no_posting_or_sid_crosses_split():
    # Independent of an optional local copy of the original data.
    rows=[dict(source=s,idx=i,sid=f"train-{k}",tokens=[str(i)],tags_skill=["O"],tags_knowledge=["O"])
          for k,(s,i,_) in enumerate(itertools.product(("house","tech"),range(20),range(30)))]
    m=make_split(rows)
    groups=[{(r["source"],r["idx"]) for r in select_rows(rows,m,role)} for role in ROLES]
    assert len(set.union(*groups))==sum(map(len,groups))==40
    frozen=read_manifest()
    sids=list(map(set,frozen["sids"].values()))
    assert len(set.union(*sids))==sum(map(len,sids))==4800
    assert set(frozen["cpu_sids"])<=set(frozen["sids"]["val"])
    assert len(set(frozen["cpu_sids"]))==200 and len(frozen["val_duplicate_fit_sids"])==177
    if DATA.exists():
        assert make_split(load_train())==frozen


def test_dual_head_loss_uses_both_first_word_outputs():
    from types import SimpleNamespace
    encoder=torch.nn.Linear(3,3)
    encoder.config=SimpleNamespace(hidden_size=3)
    m=DualTagger(encoder)
    e=torch.randn(1,5,2,3,requires_grad=True)
    pos=torch.tensor([[1,3]])
    mask=torch.tensor([[True,True]])
    tags=torch.tensor([[[1,0],[2,1]]])
    loss=m.loss(e,pos,mask,tags)
    expected=sum(m.crfs[h].nll(e[:,[1,3],h],tags[:,:,h],mask) for h in range(2))
    assert torch.allclose(loss,expected)
    loss.backward()
    assert not e.grad[:,[0,2,4]].any() and all(e.grad[:,:,h].abs().sum()>0 for h in range(2))


def test_two_head_prediction_stitches_long_words_and_keeps_empty_sentence():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    from src.p1_extract.pilot_deberta import predict

    backend = Tokenizer(models.WordPiece(vocab={"[UNK]":0, "[PAD]":1, "a":2, "##a":3}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
    model = DualTagger(BertModel(BertConfig(vocab_size=4,hidden_size=8,num_attention_heads=2,
                                            intermediate_size=8,num_hidden_layers=1)))
    with torch.no_grad():
        for h, head in enumerate(model.heads):
            head.weight.zero_()
            head.bias.copy_(torch.tensor([3.,0.,0.] if h else [0.,3.,0.]))
    sentences = [[], ["aa"]*145, ["a"]]
    result = predict(model,tok,sentences)
    assert result == {"skill":[[],["B-SKILL"]*145,["B-SKILL"]], "knowledge":[[],["O"]*145,["O"]]}
