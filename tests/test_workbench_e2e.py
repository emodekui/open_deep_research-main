import io
import unittest
from email import policy
from email.parser import BytesParser
from unittest.mock import patch
from urllib.parse import parse_qs

from tests.evaluate_workbench_e2e import request


class WorkbenchE2ERequestTest(unittest.TestCase):
    def test_form_without_attachment(self):
        with patch("tests.evaluate_workbench_e2e.urlopen", return_value=io.BytesIO(b'{"id":"task"}')) as send:
            result = request("http://example.test", "/api/research", form={"query": "原题", "document_ids": "[]"})

        self.assertEqual(result, {"id": "task"})
        submitted = send.call_args.args[0]
        self.assertEqual(submitted.get_header("Content-type"), "application/x-www-form-urlencoded")
        self.assertEqual(parse_qs(submitted.data.decode()), {"query": ["原题"], "document_ids": ["[]"]})

    def test_form_with_attachment(self):
        evidence = "官方证据\nhttps://example.test/source\n".encode("utf-8")
        with patch("tests.evaluate_workbench_e2e.urlopen", return_value=io.BytesIO(b'{"id":"task"}')) as send:
            request(
                "http://example.test", "/api/research", form={"query": "原题", "document_ids": "[]"},
                attachment=("case.txt", evidence),
            )

        submitted = send.call_args.args[0]
        content_type = submitted.get_header("Content-type")
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {content_type}\r\n\r\n".encode("ascii") + submitted.data,
        )
        fields = {part.get_param("name", header="content-disposition"): part for part in message.iter_parts()}
        self.assertEqual(fields["query"].get_payload(decode=True), "原题".encode("utf-8"))
        self.assertEqual(fields["document_ids"].get_payload(decode=True), b"[]")
        self.assertEqual(fields["files"].get_filename(), "case.txt")
        self.assertEqual(fields["files"].get_payload(decode=True), evidence)
