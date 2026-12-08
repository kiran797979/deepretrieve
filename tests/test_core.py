import unittest

from deepretrieve.core import Document, Passage, Retriever, chunk_documents, evaluate, verify_citation


DOCS = [Document("one", "en", "alpha solar inverter"),
        Document("two", "es", "energía del agua turbinas"),
        Document("three", "hi", "सिंचाई पानी बचत")]


class RetrievalTests(unittest.TestCase):
    def test_multilingual_search_and_citation(self):
        retriever = Retriever(DOCS)
        for query, gold in [("solar inverter", "one"), ("agua turbinas", "two"),
                            ("सिंचाई पानी", "three")]:
            result = retriever.search(query, k=2)
            self.assertEqual(result[0]["document_id"], gold)
            self.assertTrue(result[0]["citation_valid"])

    def test_offset_chunking_and_tamper_detection(self):
        doc = Document("long", "en", "  " + "abcdefghij" * 12)
        chunks = chunk_documents([doc], max_chars=40, overlap=10)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(verify_citation({doc.id: doc}, chunk) for chunk in chunks))
        altered = Passage("long", "en", chunks[0].start, chunks[0].end, "tampered")
        self.assertFalse(verify_citation({doc.id: doc}, altered))

    def test_modes_and_evaluation(self):
        retriever = Retriever(DOCS)
        cases = [{"query": "solar inverter", "document_id": "one"},
                 {"query": "agua turbinas", "document_id": "two"}]
        report = evaluate(retriever, cases, k=1)
        for mode in ("word", "char", "hybrid"):
            self.assertEqual(report[mode]["recall@1"], 1)
            self.assertEqual(report[mode]["citation_valid_rate"], 1)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Retriever([DOCS[0], DOCS[0]])
        retriever = Retriever(DOCS)
        for query in ("", " ", "x" * 2001):
            with self.assertRaises(ValueError):
                retriever.search(query)
        with self.assertRaises(ValueError):
            retriever.search("valid", k=0)


if __name__ == "__main__":
    unittest.main()
