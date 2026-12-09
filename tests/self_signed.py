"""A self-signed certificate for 127.0.0.1, for tests that serve an MCP server over https, which is the only scheme a
client-named server may use."""

import datetime
import ipaddress
import pathlib
from dataclasses import dataclass

import certifi
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID


@dataclass(frozen=True)
class SelfSigned:
    """The server's *certfile* and *keyfile*, and a *trust_bundle* (the usual CA bundle plus the certificate) a client
    process trusts by ``SSL_CERT_FILE``."""

    certfile: str
    keyfile: str
    trust_bundle: str


def self_signed_cert(directory: pathlib.Path) -> SelfSigned:
    """A certificate for 127.0.0.1 valid for a day, written under *directory*."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    certfile, keyfile, bundle = directory / "cert.pem", directory / "key.pem", directory / "trust.pem"
    certfile.write_bytes(cert_pem)
    keyfile.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    bundle.write_bytes(pathlib.Path(certifi.where()).read_bytes() + cert_pem)
    return SelfSigned(str(certfile), str(keyfile), str(bundle))
