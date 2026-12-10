# Data-acquisition step (optional): the project already includes data/student-por.csv.
# Source: Cortez, P. (2008). Student Performance. UCI Machine Learning Repository.
# https://doi.org/10.24432/C5TG7T  (CC BY 4.0)
dir.create("data", showWarnings = FALSE)
if (!file.exists("data/student-por.csv")) {
  zip_url <- "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
  download.file(zip_url, "data/student.zip", mode = "wb")
  unzip("data/student.zip", files = "student-por.csv", exdir = "data")
  unlink("data/student.zip")
}
