# import Modules

import os
import pickle
# from tabnanny import verbose
import numpy as np
import tensorflow as tf
from tqdm import tqdm# Updated TensorFlow imports
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical

from tensorflow.keras.layers import Input, Dense, GRU, Embedding, Add, Dropout
# from PIL import Image

# تعريف متغير عام لنموذج InceptionV3 لاستخدامه في جميع أنحاء الكود
inception_feature_model = None

# دالة لتحميل نموذج InceptionV3 مرة واحدة
def get_inception_model():
    """تحميل نموذج InceptionV3 مرة واحدة للاستخدام في جميع أنحاء البرنامج"""
    global inception_feature_model
    if inception_feature_model is None:
        print("تحميل نموذج InceptionV3...")
        base_model = InceptionV3(weights='imagenet', include_top=False, pooling='avg')
        inception_feature_model = base_model
    return inception_feature_model

# دالة predict المحسنة مع استخدام tf.function لتجنب إعادة التتبع
@tf.function(reduce_retracing=True)
def predict_features(model, image_tensor):
    """دالة تنبؤ محسنة مع تقليل إعادة التتبع"""
    return model(image_tensor, training=False)

# define local paths instead of Kaggle paths
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
WORKING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output2')

# create necessary directories if they don't exist
os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'Images'), exist_ok=True)
os.makedirs(WORKING_DIR, exist_ok=True)

print("Path for data:", BASE_DIR)
print("Path for processed files:", WORKING_DIR)

# define paths for saved files - with alternative paths for search
features_file = os.path.join(WORKING_DIR, 'features.pkl')
tokenizer_file = os.path.join(WORKING_DIR, 'tokenizer.pkl')
tokenizer_file_alt = os.path.join(WORKING_DIR, 'output2', 'tokenizer.pkl')  # alternative path
model_file = os.path.join(WORKING_DIR, 'best_model.h5')
model_file_alt = os.path.join(WORKING_DIR, 'output2', 'best_model.h5')  # alternative path
mapping_file = os.path.join(WORKING_DIR, 'mapping.pkl')
mapping_file_alt = os.path.join(WORKING_DIR, 'output2', 'mapping.pkl')  # alternative path
params_file = os.path.join(WORKING_DIR, 'params.pkl')
params_file_alt = os.path.join(WORKING_DIR, 'output2', 'params.pkl')  # alternative path

# create output directory inside WORKING_DIR if it doesn't exist (for alternative files)
os.makedirs(os.path.join(WORKING_DIR, 'output2'), exist_ok=True)

# function to save file to both primary and alternative paths
def save_to_both_paths(data, primary_path, alternative_path=None):
    """Save file to both primary and alternative paths"""
    with open(primary_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"saved to {primary_path}")
    
    if alternative_path and alternative_path != primary_path:
        with open(alternative_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"saved to {alternative_path}")

# function to search for file in multiple paths
def find_file(primary_path, alternative_paths=None):
    if alternative_paths is None:
        alternative_paths = []
    
    if os.path.exists(primary_path):
        return primary_path
    
    for alt_path in alternative_paths:
        if os.path.exists(alt_path):
            print(f"found file in alternative path: {alt_path}")
            return alt_path
    
    return None

# function to extract features from image using InceptionV3
def extract_features_from_image(image_path):
    """استخراج ميزات من صورة باستخدام نموذج InceptionV3 مدرب مسبقًا"""
    try:
        # تحميل الصورة وتحويلها للحجم المناسب
        image = load_img(image_path, target_size=(299, 299))
        # تحويل الصورة إلى مصفوفة
        image = img_to_array(image)
        # توسيع الأبعاد للنموذج
        image = np.expand_dims(image, axis=0)
        # تجهيز الصورة
        image = preprocess_input(image)
        
        # استخراج الميزات باستخدام النموذج الأساسي
        with tf.device('/CPU:0'):  # استخدام وحدة المعالجة المركزية لتقليل استهلاك الذاكرة
            # الحصول على نموذج InceptionV3 المحمل مسبقاً
            model = get_inception_model()
            # استخدام دالة التنبؤ المحسنة
            image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
            features = predict_features(model, image_tensor)
            
        return features
    except Exception as e:
        print(f"Error extracting features from {image_path}: {str(e)}")
        return None

# check if all processed files exist
features_path = find_file(features_file)
tokenizer_path = find_file(tokenizer_file, [tokenizer_file_alt])
model_path = find_file(model_file, [model_file_alt])
mapping_path = find_file(mapping_file, [mapping_file_alt])
params_path = find_file(params_file, [params_file_alt])

all_processed_files_exist = (
    features_path is not None and
    tokenizer_path is not None and
    model_path is not None and
    mapping_path is not None and
    params_path is not None
)

# variables for model and data
model = None
features = {}
tokenizer = None
mapping = {}
max_length = 0
vocab_size = 0

if all_processed_files_exist:
    print("found processed files. loading...")
    
    try:
        # load extracted features
        with open(features_path, 'rb') as f:
            features = pickle.load(f)
        print(f"loaded {len(features)} images features")
        
        # load tokenizer
        with open(tokenizer_path, 'rb') as f:
            tokenizer = pickle.load(f)
        
        # load model parameters
        with open(params_path, 'rb') as f:
            params = pickle.load(f)
            max_length = params['max_length']
            vocab_size = params['vocab_size']
        print(f"model information is loaded: max_length={max_length}, vocab_size={vocab_size}")
        
        # load mapping
        with open(mapping_path, 'rb') as f:
            mapping = pickle.load(f)
        print(f"{len(mapping)} captions are loaded")
        
        # load model
        from tensorflow.keras.models import load_model
        model_loaded = False
        
        # try loading model with different methods
        try:
            # method 1: direct loading
            model = load_model(model_path)
            model_loaded = True
            print("model loaded successfully (method 1)")
        except Exception as e1:
            print(f"failed to load model with method 1: {str(e1)}")
            
            try:
                # method 2: load model with custom scope
                model = load_model(model_path, compile=False)
                model.compile(loss='categorical_crossentropy', optimizer='adam')
                model_loaded = True
                print("model loaded successfully (method 2)")
            except Exception as e2:
                print(f"failed to load model with method 2: {str(e2)}")
                
                try:
                    # method 3: rebuild model and load weights
                    print("trying to rebuild model and load weights...")
                    # rebuild model with same structure
                    input1 = Input(shape=(2048,))
                    fe1 = Dropout(0.4)(input1)
                    fe2 = Dense(256, activation='relu')(fe1)
                    input2 = Input(shape=(max_length,))
                    se1 = Embedding(vocab_size, 256, mask_zero=True)(input2)
                    se2 = Dropout(0.4)(se1)
                    se3 = GRU(256)(se2)
                    decoder1 = Add()([fe2, se3])
                    decoder2 = Dense(256, activation='relu')(decoder1)
                    outputs = Dense(vocab_size, activation='softmax')(decoder2)
                    model = Model(inputs=[input1, input2], outputs=outputs)
                    model.compile(loss='categorical_crossentropy', optimizer='adam')
                    
                    # try loading weights only
                    model.load_weights(model_path)
                    model_loaded = True
                    print("model loaded successfully (method 3)")
                except Exception as e3:
                    print(f"failed to load model with method 3: {str(e3)}")
        
        if not model_loaded:
            print("failed to load model with all available methods")
            all_processed_files_exist = False
        else:
            print("all processed files are loaded successfully")
        
    except Exception as e:
        print(f"error during loading processed files: {str(e)}")
        print("will reprocess the data...")
        all_processed_files_exist = False

# If processed files do not exist, process the data from scratch
if not all_processed_files_exist:
    print("Processing data from scratch...")
    
    # Extract image features using InceptionV3
    features = {}
    directory = os.path.join(BASE_DIR, 'Images')
    
    if os.path.exists(directory) and len(os.listdir(directory)) > 0:
        print(f"Extracting features from images in {directory}...")
        for img_name in tqdm(os.listdir(directory)):
            # load the image from file
            img_path = os.path.join(directory, img_name)
            try:
                # استخراج الميزات باستخدام الدالة الجديدة
                feature = extract_features_from_image(img_path)
                if feature is not None:
                    # get image id
                    image_id = img_name.split('.')[0]
                    # store feature
                    features[image_id] = feature
            except Exception as e:
                print(f"error processing image {img_name}: {str(e)}")
        
        # store features in pickle
        save_to_both_paths(features, features_file)
        print(f"{len(features)} images features are saved in {features_file}")
    else:
        print(f"warning: images directory is empty or does not exist: {directory}")
    
    # load captions data
    mapping = {}
    captions_path = os.path.join(BASE_DIR, 'captions.txt')
    
    if os.path.exists(captions_path):
        print(f"now reading Captions {captions_path}")
        try:
            with open(captions_path, 'r') as f:
                next(f)
                captions_doc = f.read()
            
            # read mapping of image to captions
            for line in tqdm(captions_doc.split('\n')):
                # split the line by comma(,)
                tokens = line.split(',')
                if len(line) < 2:
                    continue
                image_id, caption = tokens[0], tokens[1:]
                # remove extension from image id
                image_id = image_id.split('.')[0]
                # convert caption list to string
                caption = " ".join(caption)
                # create list if needed
                if image_id not in mapping:
                    mapping[image_id] = []
                # store caption
                mapping[image_id].append(caption)
            
            print(f"{len(mapping)} captions are loaded")
            print(f"Sample image IDs in mapping: {list(mapping.keys())[:5]}")
            
            # save mapping
            save_to_both_paths(mapping, mapping_file, mapping_file_alt)
            print(f"{mapping_file} saved successfully")
        except Exception as e:
            print(f"error during processing captions file: {str(e)}")
    else:
        print(f"warning: captions file does not exist: {captions_path}")
    
    if not mapping:
        print("warning: no captions found. The model may not work correctly.")
    
    # preprocess the text
    def clean(mapping):
        for key, captions in mapping.items():
            for i in range(len(captions)):
                # take one caption at a time
                caption = captions[i]
                # preprocess steps
                # convert to lowercase
                caption = caption.lower()
                # delete digits, special characters ,etc
                caption = caption.replace('[^a-zA-Z]', '')
                # delete extra spaces
                caption = caption.replace('\s+', '')
                # add start and end tags to the caption
                caption = 'startseq ' + " ".join([word for word in caption.split() if len(word) > 1]) + ' endseq'
                captions[i] = caption
    
    # clean captions
    clean(mapping)
    
    # collect all captions
    all_captions = []
    for key in mapping:
        for caption in mapping[key]:
            all_captions.append(caption)
    
    # tokenize the text
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(all_captions)
    vocab_size = len(tokenizer.word_index) + 1
    
    # save tokenizer
    save_to_both_paths(tokenizer, tokenizer_file, tokenizer_file_alt)
    print(f"{tokenizer_file} saved successfully")
    
    # get maximum length of caption
    max_length = max(len(caption.split()) for caption in all_captions)
    
    # save parameters
    params = {
        'max_length': max_length,
        'vocab_size': vocab_size
    }
    save_to_both_paths(params, params_file, params_file_alt)
    print(f"{params_file} saved successfully")
    
    # train test split
    image_ids = list(mapping.keys())
    split = int(len(image_ids) * 0.90)
    train = image_ids[:split]
    test = image_ids[split:]
    
    # create data generator to get data in batches (avoids session crash)
    def data_generator(data_keys, mapping, features, tokenizer, max_length, vocab_size, batch_size):
        # loop over the images
        x1, x2, y = list(), list(), list()
        n=0
        
        while 1:
            for key in data_keys:
                n+=1
                captions = mapping[key]
                # process each caption
                for caption in captions:
                    # encode the sequence
                    seq = tokenizer.texts_to_sequences([caption])[0]
                    # split the sequence into X, y pairs
                    for i in range(1, len(seq)):
                        # split into input and output pairs
                        in_seq = seq[:i]
                        out_seq = seq[i]
                        # pad input sequences
                        in_seq = pad_sequences([in_seq],maxlen=max_length)[0]
                        out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
                        # store the sequences
                        x1.append(features[key][0])
                        x2.append(in_seq)
                        y.append(out_seq)
                if n==batch_size:
                    # convert lists to numpy arrays
                    yield [np.array(x1), np.array(x2)], np.array(y)
                    # reset lists and counter
                    x1, x2, y = list(), list(), list()
                    n=0
    
    # create model
    # encoder model
    # image feature model
    input1 = Input(shape=(2048,))  # InceptionV3 produces 2048 features
    fe1 = Dropout(0.4)(input1)
    fe2 = Dense(256, activation='relu')(fe1)
    # sequence feature layers
    input2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, 256, mask_zero=True)(input2)
    se2 = Dropout(0.4)(se1)
    se3 = GRU(256)(se2)
    
    # decoder model
    decoder1 = Add()([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)
    
    model = Model(inputs=[input1, input2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    
    # train the model
    print("starting model training...")
    epochs = 10  # you can modify this number based on your needs
    batch_size = 64
    steps = len(train) // batch_size
    
    # Check if we have enough data for training
    if steps == 0:
        print("ERROR: Not enough training data. Either the batch size is too large or there are no valid training samples.")
        print(f"Number of training samples: {len(train)}, Batch size: {batch_size}")
        if len(train) > 0:
            # Adjust batch size if we have at least some data
            batch_size = len(train)
            steps = 1
            print(f"Adjusting batch size to {batch_size} to continue training")
        else:
            print("No training data available. Check that your captions file and image directory contain valid data.")
            print("Training will be skipped.")
            # Skip to the end or handle the no-data case
            # You might want to create some dummy data for testing or exit gracefully
            exit(1)  # Exit with error code
    
    for i in range(epochs):
        print(f"Epoch {i+1}/{epochs}")
        # create data generator
        generator = data_generator(train, mapping, features, tokenizer, max_length, vocab_size, batch_size)
        
        # avoid output_signature error by not using fit directly on the generator
        loss_sum = 0
        for j in range(steps):
            # get batch of data
            batch_data, batch_labels = next(generator)
            # train model on batch
            loss = model.train_on_batch(batch_data, batch_labels)
            loss_sum += loss
            # display progress
            if j % 10 == 0:
                print(f"Batch {j}/{steps}, Loss: {loss}")
        
        # display average loss after each epoch
        avg_loss = loss_sum / steps
        print(f"Epoch {i+1}/{epochs} - Average Loss: {avg_loss}")
    
    print("اكتمل التدريب")
    
    # save the trained model
    # save the model in the main path
    model.save(model_file)
    print(f"model saved successfully in {model_file}")
    
    # save in the alternative path also for safety
    model.save(model_file_alt)
    print(f"model saved successfully in {model_file_alt}")
    
    # save parameters in the alternative path also
    params = {'max_length': max_length, 'vocab_size': vocab_size}
    save_to_both_paths(params, params_file, params_file_alt)
    
    # save tokenizer in the alternative path also
    save_to_both_paths(tokenizer, tokenizer_file, tokenizer_file_alt)
    
    # save mapping in the alternative path also
    save_to_both_paths(mapping, mapping_file, mapping_file_alt)

# generate caption for an image
def idx_to_word(integer, tokenizer):
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

# generate caption for an image

def predict_caption(model, image, tokenizer, max_length):
    # add start tag for generation process
    in_text = 'startseq'
    #  iterate over the max length of sequence
    for i in range(max_length):
        # encode input as a sequence
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        # pad the sequence to have same length as training data
        sequence = pad_sequences([sequence], max_length)
        # predict next word
        yhat = model.predict([image, sequence], verbose=0)
        # get the index with max probability
        yhat = np.argmax(yhat)
        # map integer to word
        word = idx_to_word(yhat, tokenizer)
        # check if we have reached end of caption
        if word is None:
            break
        # append word to caption
        in_text += " " + word
        # stop if we have reached end of caption
        if word == 'endseq':
            break
    return in_text

# evaluate model using BLEU score - temporarily disabled to prevent error
# this section will only run if the test variable is defined
def evaluate_model():
    try:
        from nltk.translate.bleu_score import corpus_bleu
        
        # make sure test variable is defined
        if 'test' not in globals():
            print("warning: variable 'test' is not defined. Skipping evaluation.")
            return
            
        # validate with test data
        actual, predicted = list(), list()

        for key in tqdm(test):
            # get actual caption
            captions = mapping[key]
            # predict caption for image
            y_pred = predict_caption(model, features[key], tokenizer, max_length)
            # split into words
            actual_captions=[caption.split() for caption in captions]
            y_pred = y_pred.split()
            # append to list
            actual.append(actual_captions)
            predicted.append(y_pred)

        # calculate BLEU score
        print("BLEU-1: %f" % corpus_bleu(actual, predicted, weights=(1.0, 0.0, 0.0, 0.0)))
        print("BLEU-2: %f" % corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0.0, 0.0)))
    except Exception as e:
        print(f"error during model evaluation: {str(e)}")

# when needed, call the evaluation function
# evaluate_model()

# function to analyze image and display expected description
def generate_caption(image_name):
    """analyze image and display expected description"""
    try:
        # extract image id and file name
        image_id = image_name.split('.')[0]
        image_path = os.path.join(BASE_DIR, 'Images', image_name)
        
        print(f"Processing image: {image_name}, ID: {image_id}")
        print(f"Checking if image exists at: {image_path}")
        
        # check if image exists
        if not os.path.exists(image_path):
            print(f"Error: Image not found at {image_path}")
            return "Error: Image not found"
        
        print(f"Image found. Checking if it has real captions...")
        # Check if the image has real captions
        has_real_caption = image_id in mapping
        if has_real_caption:
            print(f"Real captions found: {mapping[image_id]}")
        else:
            print(f"No real captions found for image ID: {image_id}")
            print(f"Available image IDs in mapping: {list(mapping.keys())[:5]}...")
            
        # predict caption if image features are available
        if image_id in features:
            print("Using pre-extracted features...")
            image_features = features[image_id]
        else:
            print(f"extracting features for {image_name}...")
            try:
                # استخراج الميزات باستخدام الدالة الجديدة
                feature = extract_features_from_image(image_path)
                if feature is not None:
                    image_features = feature
                    # save features for future use
                    features[image_id] = image_features
                    print("features extracted successfully")
                else:
                    print("Failed to extract features")
                    return "Error: Failed to extract features"
            except Exception as extraction_error:
                print(f"error during feature extraction: {str(extraction_error)}")
                return f"Error during feature extraction: {str(extraction_error)}"
        
        # Check if model is trained
        if model is None:
            return "النموذج غير مدرب. يرجى تشغيل model2.py بشكل منفصل لتدريب النموذج أولا."
        
        # predict caption
        print("Generating caption using model...")
        y_pred = predict_caption(model, image_features, tokenizer, max_length)
        print('-------------predict_caption-------------')
        print(y_pred)
        
        # Clean up the predicted caption (remove startseq and endseq)
        clean_caption = y_pred.replace('startseq', '').replace('endseq', '').strip()
        
        # Check if the caption is empty after cleaning
        if not clean_caption:
            print("Warning: Model generated an empty caption.")
            # If this image has real captions but the model failed to generate one,
            # it likely needs more training
            if has_real_caption:
                clean_caption = "النموذج يحتاج إلى مزيد من التدريب. الصورة لها وصف حقيقي لكن النموذج لم يستطع التنبؤ به."
            else:
                clean_caption = "النموذج لم يتمكن من توليد وصف. يرجى تشغيل model2.py بشكل منفصل لتدريب النموذج أولا."
            print("Warning: Empty caption generated. The model may need training.")
        
        # display real caption if available
        if image_id in mapping:
            print('-------------Real Caption-------------')
            for caption in mapping[image_id]:
                print(caption)
        else:
            print("no real caption available for this image in the dataset")
        
        # Return the cleaned caption
        return clean_caption
    
    except Exception as e:
        print(f"error during caption generation: {str(e)}")
        return f"Error during caption generation: {str(e)}"

# analyze a specific image
# if __name__ == "__main__":
    # generate_caption('600.Mixed Wallpapers.Pack.149.HD.akoam (129).jpg')
