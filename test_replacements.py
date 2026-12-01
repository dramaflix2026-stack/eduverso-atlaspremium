"""No API calls, no production volume: regression tests for replacement batches."""
import os, tempfile, unittest, io, zipfile, json
from unittest.mock import patch
from pathlib import Path
from PIL import Image

sandbox=tempfile.TemporaryDirectory()
os.environ["DATA_DIR"]=sandbox.name
os.environ["STUDIO_PASSWORD"]="test"
os.environ["SESSION_SECRET"]="test-secret"
os.environ["OPENAI_API_KEY"]="test-not-real"
os.environ["IMAGE_MODEL"]="gpt-image-1-mini"
os.environ["IMAGE_QUALITY"]="medium"
os.environ["COOKIE_SECURE"]="false"
import app as studio

class ReplacementTests(unittest.TestCase):
    def setUp(self):
        fixture_path=Path(__file__).parent / "replacement_test_fixtures.json"
        fixture={j["id"]:j for j in json.loads(fixture_path.read_text(encoding="utf-8"))}
        patcher=patch.dict(studio.REPLACEMENT_JOBS,fixture,clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        with studio.connection() as db:
            db.execute("DELETE FROM attempts")
            db.execute("DELETE FROM pilot_batches")
            db.execute("UPDATE images SET status='pending',filename=NULL")
        self.client=studio.app.test_client()
        with self.client.session_transaction() as session:
            session["logged_in"]=True
            session["csrf"]="test-csrf"
        Image.new("RGB",(16,16)).save(studio.DATA/"pilot-reference.png")
        self.headers={"X-CSRF-Token":"test-csrf"}
    def attempt(self, image_id, version, decision=None, status="completed", error=None):
        with studio.connection() as db:
            cur=db.execute("INSERT INTO attempts(image_id,started_at,status,model,quality,estimate_usd,prompt_version,human_decision,error) VALUES(?,?,?,?,?,?,?,?,?)",(image_id,studio.utcnow(),status,"mock","medium",0,version,decision,error))
            ident=cur.lastrowid
            if status=="completed":
                name=f"test-{ident}.webp"
                Image.new("RGB",(16,16)).save(studio.FILES/name)
                db.execute("UPDATE attempts SET filename=? WHERE id=?",(name,ident))
            return ident
    def test_inventory_and_priorities(self):
        self.assertEqual(set(studio.REPLACEMENT_JOBS),{252,253,254})
        self.assertEqual({i for i,j in studio.REPLACEMENT_JOBS.items() if j["priority"]=="P0"},set())
    def test_empty_production_queue_rejects_corrective_batch(self):
        with patch.dict(studio.REPLACEMENT_JOBS,{},clear=True), patch.object(studio.threading,"Thread") as thread:
            response=self.client.post("/api/pilot/start",json={"ids":[252],"corrective":True},headers=self.headers)
            self.assertEqual(response.status_code,400)
            thread.assert_not_called()
    def test_old_approval_does_not_skip_correction(self):
        self.attempt(252,"manifest-v4","approved")
        with studio.connection() as db:
            self.assertTrue(studio.replacement_eligible(db,252))
        self.attempt(252,studio.REPLACEMENT_VERSION)
        with studio.connection() as db:
            self.assertFalse(studio.replacement_eligible(db,252))
    def test_corrective_export_only(self):
        self.attempt(1,"manifest-v4","approved")
        self.attempt(252,"manifest-v4","approved")
        self.attempt(253,studio.REPLACEMENT_VERSION,"approved")
        response=self.client.get("/api/export?replacements=1")
        self.assertEqual(response.status_code,200)
        with zipfile.ZipFile(io.BytesIO(response.data)) as archive:
            self.assertEqual({n for n in archive.namelist() if n.endswith(".webp")},{"253.webp"})
    def test_invalid_id_rejected_and_review_skipped(self):
        with patch.object(studio.threading,"Thread") as thread:
            response=self.client.post("/api/pilot/start",json={"ids":[1],"corrective":True},headers=self.headers)
            self.assertEqual(response.status_code,400)
            self.attempt(252,studio.REPLACEMENT_VERSION)
            response=self.client.post("/api/pilot/start",json={"ids":[252,253,253],"corrective":True},headers=self.headers)
            self.assertEqual(response.status_code,202)
            self.assertEqual(response.json["ids"],[253])
            thread.return_value.start.assert_called_once()
    def test_scene_refusal_continues_but_quota_stops(self):
        with studio.connection() as db:
            batch=db.execute("INSERT INTO pilot_batches(ids_json,status,started_at) VALUES(?,?,?)",("[252,253,254]","running",studio.utcnow())).lastrowid
        calls=[]
        def start(image_id,batch_id):
            calls.append(image_id)
            error="Solicitação recusada pela política de segurança do provedor." if image_id==252 else "API HTTP 429"
            ident=self.attempt(image_id,studio.REPLACEMENT_VERSION,status="failed",error=error)
            return studio.jsonify(attempt_id=ident),202
        with patch.object(studio,"start_attempt",side_effect=start):
            studio.run_pilot_batch(batch,[252,253,254],True)
        self.assertEqual(calls,[252,253])
        with studio.connection() as db:
            row=db.execute("SELECT status,error FROM pilot_batches WHERE id=?",(batch,)).fetchone()
        self.assertEqual(row["status"],"stopped")
        self.assertIn("252",row["error"])
        self.assertIn("429",row["error"])
    def test_prompt_includes_correction_without_api_calls(self):
        with studio.app.app_context(), patch.object(studio.GENERATION_POOL,"submit") as submit:
            response,status=studio.start_attempt(252)
            self.assertEqual(status,202)
            ident=response.get_json()["attempt_id"]
        with studio.connection() as db:
            row=db.execute("SELECT prompt_version,prompt_text FROM attempts WHERE id=?",(ident,)).fetchone()
        self.assertEqual(row["prompt_version"],studio.REPLACEMENT_VERSION)
        self.assertIn(studio.REPLACEMENT_JOBS[252]["prompt"],row["prompt_text"])
        submit.assert_called_once()

if __name__=="__main__":
    unittest.main()
