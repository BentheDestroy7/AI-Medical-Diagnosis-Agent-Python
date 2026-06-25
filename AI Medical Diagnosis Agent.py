#Benjamin Van der Ploeg
#101139487
#COMP3106A Assignment 2

import pandas as pd
import numpy as np

def naive_bayes_classifier(dataset_filepath, patient_measurements):  
          
    # Read in csv file into 3 seperate databases, one containing all values, one with just healthy diagnosis, and one with just diseased
    database = pd.read_csv(dataset_filepath, header=None)
    database.columns = ['Class', 'Temperature', 'Heart Rate']
    database_healthy = database[database['Class'] == 'healthy']
    database_diseased = database[database['Class'] == 'diseased']

    # Calculate the mean and standard deviations using the database values
    healthy_temperature_mean = database_healthy['Temperature'].mean()
    healthy_heart_rate_mean = database_healthy['Heart Rate'].mean()
    diseased_temperature_mean = database_diseased['Temperature'].mean()
    diseased_heart_rate_mean = database_diseased['Heart Rate'].mean()
    healthy_temperature_standard_deviation = database_healthy['Temperature'].std()
    healthy_heart_rate_standard_deviation = database_healthy['Heart Rate'].std()
    diseased_temperature_standard_deviation = database_diseased['Temperature'].std()
    diseased_heart_rate_standard_deviation = database_diseased['Heart Rate'].std()
    
    # Calculate prior probabilities
    prior_health_probability = len(database_healthy) / len(database)
    prior_disease_probability = len(database_diseased) / len(database)

    # Function to calculate the Gaussian probability based on supplied equation
    def gaussian_probability(x, mean, standard_deviation):
        # if statment to catch devision of zero
        if standard_deviation == 0:
            return 0  
        return (1 / (np.sqrt(2 * np.pi) * standard_deviation)) * np.exp(-0.5 * ((x - mean) / standard_deviation) ** 2)

    # Calculate likelihoods based on the supplied vitals
    likelihood_healthy_temperature = gaussian_probability(patient_measurements[0], healthy_temperature_mean, healthy_temperature_standard_deviation)
    likelihood_healthy_heart_rate = gaussian_probability(patient_measurements[1], healthy_heart_rate_mean, healthy_heart_rate_standard_deviation)
    likelihood_diseased_temperature = gaussian_probability(patient_measurements[0], diseased_temperature_mean, diseased_temperature_standard_deviation)
    likelihood_diseased_heart_rate = gaussian_probability(patient_measurements[1], diseased_heart_rate_mean, diseased_heart_rate_standard_deviation)
    likelihood_healthy = likelihood_healthy_heart_rate * likelihood_healthy_temperature
    likelihood_diseased = likelihood_diseased_heart_rate * likelihood_diseased_temperature

    # Calculate posterior probabilities using Bayes theorem
    posterior_healthy_probability = likelihood_healthy * prior_health_probability
    posterior_diseased_probability = likelihood_diseased * prior_disease_probability

    # Normalize to get probabilities 
    total_posterior_probability = posterior_healthy_probability + posterior_diseased_probability
    posterior_healthy_probability = posterior_healthy_probability / total_posterior_probability
    posterior_diseased_probability = posterior_diseased_probability / total_posterior_probability
    class_probabilities = [float(posterior_healthy_probability), float(posterior_diseased_probability)]

    # Determine the most likely class
    if(posterior_diseased_probability > posterior_healthy_probability):
      most_likely_class = 'diseased'
    else:
      most_likely_class = 'healthy'

    return most_likely_class, class_probabilities


