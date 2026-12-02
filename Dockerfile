FROM python:3.11-slim
RUN pip install --no-cache-dir mealpy==3.0.3 numpy pandas scipy matplotlib
ENV PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/mpl
WORKDIR /app
# workload files and code are copied into the image; results go to /work (the Windows folder)
COPY data /app/data
COPY run_experiment.py /app/
COPY sensitivity.py /app/
CMD ["python", "-u", "/app/run_experiment.py"]
