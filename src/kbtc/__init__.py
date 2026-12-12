# Use the operating system's certificate store for HTTPS (needed on machines
# where security software adds its own root certificate, e.g. Cisco Umbrella).
import truststore

truststore.inject_into_ssl()
