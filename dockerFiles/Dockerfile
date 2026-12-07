FROM r-base:4.6.1

# Install system libraries needed for PNG rendering (cairo) and fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    libcairo2-dev \
    libfontconfig1-dev \
    fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY visualization.R .
COPY benchFile.RData .

CMD ["Rscript", "visualization.R"]