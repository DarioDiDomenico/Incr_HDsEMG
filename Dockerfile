# Replication image for "Long-Term Upper-Limb Prosthesis Myocontrol via
# High-Density sEMG and Incremental Learning" (Di Domenico et al., RA-L 2024).
# CPU only: LDA, kNN and (random-feature) regularised least squares.
#
# The DELTA dataset (1.5 GB, CC BY 4.0) is not in the image, see docker/README.md:
#
#   bash docker/get_data.sh "$PWD/data"
#   docker build -t incremg:demo .
#   mkdir -p out
#   docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data/DELTA:/data/DELTA:ro" \
#       -v "$PWD/out:/out" incremg:demo
FROM python:3.10-slim-bookworm

ENV PYTHONUNBUFFERED=1 MPLBACKEND=Agg MPLCONFIGDIR=/work/.mpl

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Versions of early 2024 (README: Python 3.10.12). numpy < 2: the code uses np.NaN.
RUN pip install --no-cache-dir --retries 10 --timeout 60 \
        "numpy==1.26.4" "scipy==1.12.0" "scikit-learn==1.4.1.post1" \
        "river==0.21.0" "pyyaml==6.0.1" "matplotlib==3.8.3" "seaborn==0.13.2" \
        "pandas==2.1.4" "h5py==3.10.0" "Cython==0.29.37" "setuptools==69.1.1" "wheel==0.42.0"

# choldate at its state of 2024, over https: GitHub no longer serves git:// addresses.
RUN pip install --no-cache-dir --no-build-isolation \
        "git+https://github.com/jcrudy/choldate.git@0d92a523f8da083031faa0eb187a7b0f287afe69"

COPY Incr_HDsEMG /opt/Incr_HDsEMG
COPY docker /opt/demo
RUN useradd --create-home demo \
    && mkdir -p /work /out && chmod 1777 /work /out
WORKDIR /work
USER demo
CMD ["bash", "/opt/demo/run_demo.sh"]
