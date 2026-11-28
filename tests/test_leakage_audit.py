from __future__ import annotations
import csv, json, subprocess, sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crisismmd.data import EXPECTED_LABEL_NAMES
from crisismmd.leakage import _phash_cross_split_pairs, normalise_text, run_leakage_audit

def write(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
def pair(key, tweet, split, text, img=""):
    return {"pair_key":key,"tweet_id":tweet,"image_path":img,"image_local_path":img,
            "tweet_text":text,"source_split":split,"event_name":"storm"}
def label(task,key,index,split):
    return {"pair_key":key,"source_split":split,"label_index":index,
            "label_name":EXPECTED_LABEL_NAMES[task][index]}
def fixture(tmp):
    p=tmp/"processed"; im=tmp/"images"; (im/"train").mkdir(parents=True); (im/"test").mkdir()
    Image.new("RGB",(80,80),"red").save(im/"train"/"a.png")
    Image.new("RGB",(80,80),"red").save(im/"test"/"b.png")
    rows=[
      pair("a","tweet-1","train","RT @user Flood rescue NOW! https://example.org","train/a.png"),
      pair("b","tweet-2","test","flood rescue now","test/b.png"),
      pair("c","tweet-3","dev","مرحبا بالعالم"),
      pair("d","tweet-1","train","Completely different short"),
      pair("e","tweet-5","dev","  Flood rescue now  "),
    ]
    write(p/"master_pairs.csv",tuple(rows[0]),rows)
    hc=[label("humanitarian","a",0,"train"),label("humanitarian","b",1,"test"),
        label("humanitarian","c",2,"dev"),label("humanitarian","d",0,"train")]
    ic=[label("informative","a",0,"train"),label("informative","b",1,"test")]
    cols=("pair_key","source_split","label_index","label_name")
    write(p/"humanitarian_labels.csv",cols,hc); write(p/"informative_labels.csv",cols,ic)
    return p,im
def read(path):
    with path.open(encoding="utf-8",newline="") as f: return list(csv.DictReader(f))

def test_detects_id_text_image_split_and_cross_task_overlap(tmp_path):
    p,im=fixture(tmp_path); out=tmp_path/"out"
    s=run_leakage_audit(p,im,out)
    kinds={x["issue_type"] for x in read(out/"leakage_issues.csv")}
    assert "repeated_tweet_id" in kinds
    assert "split_leakage" in kinds
    assert any(row["entity_type"] == "normalised_text_duplicate" for row in read(out/"duplicate_entities.csv"))
    assert "possible_non_english_text" in kinds
    assert "perceptual_image_split_leakage" in kinds
    assert "retweet_marker" in kinds and "very_short_text" in kinds
    assert s["cross_task_pair_overlap_count"]==2
    assert s["rows_filtered"]==0 and s["master_pair_rows_audited"]==5
    assert len(read(out/"duplicate_entities.csv")) >= 4
    assert json.loads((out/"leakage_audit.json").read_text())["rows_filtered"]==0

def test_cross_task_split_difference_is_not_misreported_as_within_task_leakage(tmp_path):
    p, im = fixture(tmp_path)
    master_path = p / "master_pairs.csv"
    rows = read(master_path)
    for row in rows:
        row["humanitarian_source_split"] = row["source_split"]
        row["informative_source_split"] = row["source_split"]
    # Pair a remains humanitarian/train but is officially informative/dev.
    row_a = next(row for row in rows if row["pair_key"] == "a")
    row_a["informative_source_split"] = "dev"
    row_a["source_split"] = ""
    write(master_path, tuple(rows[0]), rows)

    info_path = p / "informative_labels.csv"
    info_labels = read(info_path)
    next(row for row in info_labels if row["pair_key"] == "a")["source_split"] = "dev"
    write(info_path, tuple(info_labels[0]), info_labels)

    summary = run_leakage_audit(p, im, tmp_path / "out")
    issues = read(tmp_path / "out" / "leakage_issues.csv")
    assert not any(
        row["issue_type"] == "label_master_split_mismatch" and "a" in row["pair_keys"].split(";")
        for row in issues
    )
    assert summary["rows_filtered"] == 0


def test_normalisation_collapses_case_punctuation_url_and_mentions():
    assert normalise_text("Flood! @person https://x.test") == normalise_text("FLOOD")

def test_label_index_name_conflict_and_duplicate_label_are_reported(tmp_path):
    p,im=fixture(tmp_path)
    path=p/"humanitarian_labels.csv"; rows=read(path)
    rows[1]["label_name"]="affected_individuals"
    rows.append(rows[0].copy())
    write(path,tuple(rows[0]),rows)
    s=run_leakage_audit(p,im,tmp_path/"out")
    kinds={x["issue_type"] for x in read(tmp_path/"out"/"leakage_issues.csv")}
    assert "invalid_or_mismatched_label" in kinds
    assert "duplicate_task_label_row" in kinds
    assert "conflicting_duplicate_labels" not in kinds
    assert s["rows_filtered"]==0

def test_conflicting_duplicate_labels_and_split_mismatch(tmp_path):
    p,im=fixture(tmp_path); path=p/"humanitarian_labels.csv"; rows=read(path)
    rows.append(label("humanitarian","a",3,"test"))
    write(path,tuple(rows[0]),rows)
    run_leakage_audit(p,im,tmp_path/"out")
    kinds={x["issue_type"] for x in read(tmp_path/"out"/"leakage_issues.csv")}
    assert "conflicting_duplicate_labels" in kinds
    assert "label_master_split_mismatch" in kinds

def test_cli_and_overwrite_guard(tmp_path):
    p,im=fixture(tmp_path); script=Path(__file__).resolve().parents[1]/"scripts"/"audit_leakage.py"
    out=tmp_path/"out"
    r=subprocess.run([sys.executable,str(script),"--processed-dir",str(p),"--image-root",str(im),
                      "--output-dir",str(out)],capture_output=True,text=True)
    assert r.returncode==0,r.stderr
    assert "Duplicate/leakage/label audit: complete" in r.stdout
    try: run_leakage_audit(p,im,out)
    except FileExistsError: pass
    else: assert False,"overwrite guard did not fire"


def test_perceptual_hash_finds_near_match_at_threshold():
    records=[{"image_phash":"0000000000000000","source_split":"train"},
             {"image_phash":"000000000000000f","source_split":"test"}]
    found=_phash_cross_split_pairs(records,4)
    assert len(found)==1 and found[0][2]==4
