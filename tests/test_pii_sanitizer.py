# -*- coding: utf-8 -*-
import unittest
from pipeline.pii_sanitizer import MessagePIISanitizer

class TestMessagePIISanitizer(unittest.TestCase):

    def setUp(self):
        self.sanitizer = MessagePIISanitizer()

    def test_sanitize_phone_numbers(self):
        msg = "Lien he ngay 0912345678 hoac +84987654321 de nhan thuong."
        clean, manifest = self.sanitizer.sanitize(msg)
        self.assertNotIn("0912345678", clean)
        self.assertNotIn("+84987654321", clean)
        self.assertIn("[PHONE_REDACTED]", clean)
        self.assertEqual(len(manifest["phone"]), 2)

    def test_sanitize_otp_codes(self):
        msg = "Ma OTP cua ban la 839201. Khong chia se ma nay voi bat ky ai."
        clean, manifest = self.sanitizer.sanitize(msg)
        self.assertNotIn("839201", clean)
        self.assertIn("[OTP_REDACTED]", clean)
        self.assertEqual(len(manifest["otp"]), 1)

    def test_sanitize_bank_account(self):
        msg = "Vui long chuyen tien vao STK: 1903657891234 tai Vietcombank."
        clean, manifest = self.sanitizer.sanitize(msg)
        self.assertNotIn("1903657891234", clean)
        self.assertIn("[ACCOUNT_REDACTED]", clean)
        self.assertEqual(len(manifest["account"]), 1)

    def test_sanitize_cccd(self):
        msg = "Xac thuc dinh danh CCCD: 001202009876 truoc 24h."
        clean, manifest = self.sanitizer.sanitize(msg)
        self.assertNotIn("001202009876", clean)
        self.assertIn("[CITIZEN_ID_REDACTED]", clean)

    def test_sanitize_cmnd_9_digits_accented_and_unaccented(self):
        for msg in (
            "Vui long gui so chung minh nhan dan 123456789 de xac nhan.",
            "Cung cấp số chứng minh nhân dân: 123456789 ngay trong 24h.",
        ):
            clean, manifest = self.sanitizer.sanitize(msg)
            self.assertNotIn("123456789", clean)
            self.assertIn("[CITIZEN_ID_REDACTED]", clean)
            self.assertEqual(manifest["cccd"], ["123456789"])

    def test_sanitize_balance(self):
        msg = "Bien dong so du: -500,000 VND. So du con lai: 15,200,000 VND."
        clean, manifest = self.sanitizer.sanitize(msg)
        self.assertNotIn("500,000 VND", clean)
        self.assertIn("[BALANCE_REDACTED]", clean)

    def test_preserve_urls_and_mask_short_tk_alias(self):
        msg = "Truy cap https://vietcombank-login.xyz/vcb va chuyen vao tk 1903456789012 hoac goi 0912345678."
        clean, manifest = self.sanitizer.sanitize(msg)
        self.assertIn("https://vietcombank-login.xyz/vcb", clean)
        self.assertIn("[ACCOUNT_REDACTED]", clean)
        self.assertIn("[PHONE_REDACTED]", clean)
        self.assertNotIn("1903456789012", clean)
        self.assertNotIn("0912345678", clean)
        self.assertEqual(len(manifest["account"]), 1)
        self.assertEqual(len(manifest["phone"]), 1)

    def test_clean_message_unchanged(self):
        msg = "Vietcombank tran trong thong bao chuong trinh tri an khach hang nam 2026."
        clean, manifest = self.sanitizer.sanitize(msg)
        self.assertEqual(clean, msg)
        self.assertFalse(any(manifest.values()))

if __name__ == "__main__":
    unittest.main()
