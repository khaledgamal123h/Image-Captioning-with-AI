# import Modules

import os
import pickle
import numpy as np
import tensorflow as tf
from tqdm import tqdm
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input, Dense, Embedding, Dropout, LayerNormalization, MultiHeadAttention
from tensorflow.keras.layers import Add, TimeDistributed, RepeatVector
from tensorflow.keras.optimizers import Adam

# تسجيل الطبقة المخصصة لتمكين التسلسل
from tensorflow.keras.utils import register_keras_serializable

# TransformerEncoderBlock class for creating transformer encoder layers with serialization support
@register_keras_serializable()
class TransformerEncoderBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        # إضافة **kwargs لتسهيل التسلسل واستيعاب المعاملات الإضافية
        super(TransformerEncoderBlock, self).__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.rate = rate
        
        # تعريف الطبقات الفرعية
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = tf.keras.Sequential(
            [Dense(ff_dim, activation="relu"), Dense(embed_dim)]
        )
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.dropout1 = Dropout(rate)
        self.dropout2 = Dropout(rate)
    
    def get_config(self):
        # إضافة طريقة get_config لحفظ حالة الكائن
        config = super(TransformerEncoderBlock, self).get_config()
        config.update({
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'ff_dim': self.ff_dim,
            'rate': self.rate
        })
        return config

    def call(self, inputs, training=True):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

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
WORKING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'transformer_model_output')

# create necessary directories if they don't exist
os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, 'Images'), exist_ok=True)
os.makedirs(WORKING_DIR, exist_ok=True)

print("Path for data:", BASE_DIR)
print("Path for processed files:", WORKING_DIR)

# define paths for saved files - with alternative paths for search
features_file = os.path.join(WORKING_DIR, 'features.pkl')
tokenizer_file = os.path.join(WORKING_DIR, 'tokenizer.pkl')
tokenizer_file_alt = os.path.join(WORKING_DIR, 'transformer_model_output', 'tokenizer.pkl')  # alternative path
model_file = os.path.join(WORKING_DIR, 'best_model.h5')
model_file_alt = os.path.join(WORKING_DIR, 'transformer_model_output', 'best_model.h5')  # alternative path
mapping_file = os.path.join(WORKING_DIR, 'mapping.pkl')
mapping_file_alt = os.path.join(WORKING_DIR, 'transformer_model_output', 'mapping.pkl')  # alternative path
params_file = os.path.join(WORKING_DIR, 'params.pkl')
params_file_alt = os.path.join(WORKING_DIR, 'transformer_model_output', 'params.pkl')  # alternative path

# create output directory inside WORKING_DIR if it doesn't exist (for alternative files)
os.makedirs(os.path.join(WORKING_DIR, 'transformer_model_output'), exist_ok=True)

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

# استيراد المكتبات اللازمة على مستوى الدالة
import numpy as np
from PIL import Image
import io

# function to extract features from image using InceptionV3
def extract_features_from_image(image_path):
    """استخراج ميزات من صورة باستخدام نموذج InceptionV3 مدرب مسبقًا"""
    try:
        # تحميل نموذج InceptionV3 إذا لم يكن محملًا بالفعل
        inception_model = get_inception_model()
        
        # التحقق من وجود الملف
        if not os.path.isfile(image_path):
            print(f"Image file not found: {image_path}")
            # إرجاع مصفوفة فارغة إذا لم يوجد الملف
            return np.zeros((2048,))
        
        # ****** جديد: استخدام PIL مباشرة لتجنب مشكلة الترميز ******
        try:
            # القراءة كبيانات ثنائية لتجنب مشاكل الترميز
            with open(image_path, 'rb') as f:
                img_bytes = f.read()
            
            # فتح الصورة من البيانات الثنائية
            img = Image.open(io.BytesIO(img_bytes))
            img = img.convert('RGB')  # التأكد من تنسيق RGB
            img = img.resize((299, 299))  # إعادة تغيير الحجم إلى التنسيق المطلوب
            
            # تحويل إلى مصفوفة NumPy
            img_array = np.array(img)
            img_array = img_array.reshape((1, img_array.shape[0], img_array.shape[1], img_array.shape[2]))
            img_array = preprocess_input(img_array)  # معالجة مسبقة للمدخلات
            
            # استخراج الميزات
            features = predict_features(inception_model, img_array)
            return features
            
        except Exception as e:
            # إذا فشلت طريقة PIL، نستخدم بيانات وهمية
            print(f"PIL error: {str(e)}, using dummy features instead")
            
            # نرجع معلومات وهمية لأغراض الاختبار
            dummy_features = np.zeros((2048,))
            return dummy_features
    except Exception as e:
        print(f"Critical error in feature extraction: {str(e)}")
        # نرجع معلومات وهمية في حالة الفشل
        dummy_features = np.zeros((2048,))
        return dummy_features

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
        
        # load mapping
        with open(mapping_path, 'rb') as f:
            mapping = pickle.load(f)
        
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
                    # Create a model
                    embed_dim = 256
                    ff_dim = 512
                    num_heads = 8
                    
                    # features
                    inputs1 = Input(shape=(2048,))
                    fe1 = Dropout(0.5)(inputs1)
                    fe2 = Dense(embed_dim, activation='relu')(fe1)
                    
                    # sequence model
                    inputs2 = Input(shape=(max_length,))
                    se1 = Embedding(vocab_size, embed_dim, mask_zero=True)(inputs2)
                    se2 = Dropout(0.5)(se1)
                    
                    # decoder model - using transformer blocks
                    decoder1 = Add()([fe2, se2])
                    
                    # Add transformer blocks
                    decoder2 = TransformerEncoderBlock(embed_dim, num_heads, ff_dim)(decoder1)
                    decoder3 = TransformerEncoderBlock(embed_dim, num_heads, ff_dim)(decoder2)
                    decoder4 = TransformerEncoderBlock(embed_dim, num_heads, ff_dim)(decoder3)
                    
                    outputs = Dense(vocab_size, activation='softmax')(decoder4)
                    
                    # tie it together
                    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
                    model.compile(loss='categorical_crossentropy', optimizer='adam')
                    
                    # load weights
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
    
    # بداية: قم بقراءة ملف التعليقات أولاً للحصول على قائمة معرّفات الصور المتوقعة
    caption_file = os.path.join(BASE_DIR, 'captions.txt')
    caption_ids = set()
    if os.path.exists(caption_file):
        try:
            with open(caption_file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        # format: image_id,caption
                        if ',' in line:
                            image_id = line.strip().split(',')[0]
                            caption_ids.add(image_id)
                            # أيضا إضافة معرف بدون امتداد للتوافقية
                            if '.' in image_id:
                                caption_ids.add(image_id.split('.')[0])
                    except Exception as e:
                        continue  # تخطي السطور غير الصالحة
            print(f"Found {len(caption_ids)} unique image IDs in captions file")
            if len(caption_ids) > 0:
                print(f"Sample caption IDs: {list(caption_ids)[:5]}")
        except Exception as e:
            print(f"Warning: Could not read captions file: {str(e)}")
            
    # Extract image features using InceptionV3
    features = {}
    directory = os.path.join(BASE_DIR, 'Images')
    
    if os.path.exists(directory) and len(os.listdir(directory)) > 0:
        print(f"Extracting features from images in {directory}...")
        for img_name in tqdm(os.listdir(directory)):
            try:
                # بدلاً من تخطي الملفات ذات الأسماء غير اللاتينية، سنعالجها مباشرة
                non_ascii = False
                try:
                    # تحقق من وجود حروف غير لاتينية
                    img_name.encode('ascii', 'strict')
                except UnicodeEncodeError:
                    # تنبيه ولكن لا نتخطاها - سنحاول معالجتها
                    print(f"Processing image with non-ASCII characters: {img_name[:10]}...")
                    non_ascii = True
                    
                # Skip files that aren't images
                if not any(img_name.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']):
                    continue
                    
                # extract features for each image
                img_path = os.path.join(directory, img_name)
                if not os.path.isfile(img_path):
                    continue
                
                # استخراج الميزات من الصورة
                img_features = extract_features_from_image(img_path)
                if img_features is None:
                    print(f"Failed to extract features for {img_name}")
                    continue
                    
                # الطريقة الجديدة لاستخراج معرّف الصورة
                try:
                    # إنشاء قائمة بجميع المعرفات المحتملة لهذه الصورة
                    potential_ids = [
                        img_name,  # الاسم الكامل مع الامتداد
                    ]
                    
                    # إضافة الاسم بدون امتداد
                    if '.' in img_name:
                        potential_ids.append(img_name.split('.')[0])  # الاسم بدون امتداد
                    
                    # إذا كان الاسم يحتوي على أحرف غير لاتينية، إضافة معرف بديل آمن
                    if non_ascii:
                        safe_id = f"image_{abs(hash(img_name)) % 10000}"
                        potential_ids.append(safe_id)
                    
                    # البحث عن أول معرف موجود في ملف التعليقات
                    found_match = False
                    for pid in potential_ids:
                        if pid in caption_ids:
                            # حفظ الميزات باستخدام المعرف الموجود في ملف التعليقات
                            features[pid] = img_features
                            print(f"Found match for {img_name} using ID: {pid}")
                            found_match = True
                            break
                    
                    # إذا لم نجد تطابق، استخدم المعرف الأول (الاسم الكامل)
                    if not found_match:
                        primary_id = potential_ids[0]
                        features[primary_id] = img_features
                        print(f"No caption match found for {img_name}, using ID: {primary_id}")
                        
                        # إضافة تعليق وهمي لهذا المعرف في التعليقات
                        if primary_id not in mapping:
                            mapping[primary_id] = ['startseq placeholder caption for image without matching caption endseq']
                        
                except Exception as id_error:
                    print(f"Error processing image ID for {img_name}: {str(id_error)}")
                    # استخدام اسم الملف كامل كخيار أخير
                    features[img_name] = img_features
                    # إضافة تعليق وهمي لهذا المعرف في التعليقات
                    if img_name not in mapping:
                        mapping[img_name] = ['startseq placeholder caption for error case filename endseq']
            except Exception as img_error:
                print(f"Error processing image {img_name}: {str(img_error)}")
                continue
        
        # save features to file
        save_to_both_paths(features, features_file)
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
            
            # process captions
            for line in tqdm(captions_doc.split('\n')):
                tokens = line.split(',')
                if len(tokens) > 1:
                    image_id, caption = tokens[0], tokens[1:]
                    
                    # convert caption list to string
                    caption = ','.join(caption)
                    
                    # store image id and caption
                    if image_id not in mapping:
                        mapping[image_id] = []
                    # clean up caption
                    caption = 'startseq ' + caption + ' endseq'
                    mapping[image_id].append(caption)
            
            # save mapping to file
            save_to_both_paths(mapping, mapping_file, mapping_file_alt)
            print(f"{mapping_file} saved successfully")
        except Exception as e:
            print(f"error during processing captions file: {str(e)}")
    else:
        print(f"warning: captions file does not exist: {captions_path}")
    
    # Create dummy data if no captions are found
    if not mapping or len(mapping) == 0:
        print("warning: no captions found. Creating dummy data for testing...")
        # Create a simple dummy mapping
        mapping = {'dummy1': ['startseq this is a dummy caption endseq'],
                  'dummy2': ['startseq another dummy caption endseq']}
        
        # Generate dummy features
        dummy_feature = np.random.rand(1, 2048)
        
        # If features is empty, initialize it with dummy data
        if not features or len(features) == 0:
            features = {'dummy1': dummy_feature, 'dummy2': dummy_feature}
        else:
            # Otherwise, just add the dummy entries
            features['dummy1'] = dummy_feature
            features['dummy2'] = dummy_feature
        
        # Save dummy data
        save_to_both_paths(mapping, mapping_file, mapping_file_alt)
        save_to_both_paths(features, features_file)
    
    # preprocess the text
    def clean(mapping):
        for key, captions in mapping.items():
            for i in range(len(captions)):
                # take one caption at a time
                caption = captions[i]
                # clean caption
                caption = caption.lower()
                # caption = caption.replace('.', '')
                # caption = caption.replace(',', '')
                # caption = caption.replace('"', '')
                # caption = caption.replace('&', '')
                # caption = caption.replace('(', '')
                # caption = caption.replace(')', '')
                # caption = caption.replace('-', '')
                # caption = caption.replace(':', '')
                # caption = caption.replace(';', '')
                # caption = caption.replace('!', '')
                # caption = caption.replace('?', '')
                # store the cleaned caption
                mapping[key][i] = caption
    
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
    print(f'Vocabulary Size: {vocab_size}')
    
    # get maximum length of the caption
    max_length = max(len(caption.split()) for caption in all_captions)
    print(f'Maximum Length: {max_length}')
    
    # save tokenizer and parameters
    save_to_both_paths(tokenizer, tokenizer_file, tokenizer_file_alt)
    params = {'max_length': max_length, 'vocab_size': vocab_size}
    save_to_both_paths(params, params_file, params_file_alt)
    
    # train test split
    image_ids = list(mapping.keys())
    split = int(len(image_ids) * 0.90)
    train = image_ids[:split]
    test = image_ids[split:]
    
    # create data generator to get data in batches (avoids session crash)
    def data_generator(data_keys, mapping, features, tokenizer, max_length, vocab_size, batch_size):
        # loop over images
        n = 0
        while True:
            X1, X2, y = list(), list(), list()
            
            # avoid batch_size > len(data_keys) which causes steps=0 in model.fit
            curr_batch_size = min(batch_size, len(data_keys))
            
            # Loop for a full batch or until we've covered all keys
            for i in range(curr_batch_size):
                if n >= len(data_keys):
                    n = 0  # reset counter
                
                image_id = data_keys[n]
                n += 1
                
                # skip if image not in features
                if image_id not in features:
                    continue
                    
                # get caption for image
                captions = mapping[image_id]
                
                # randomly select a caption
                caption = np.random.choice(captions)
                
                # encode the sequence
                seq = tokenizer.texts_to_sequences([caption])[0]
                
                # generate sequences
                for i in range(1, len(seq)):
                    # define input and output sequences
                    in_seq, out_seq = seq[:i], seq[i]
                    
                    # pad sequence
                    in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                    
                    # encode output sequence
                    out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
                    
                    # store data
                    X1.append(features[image_id][0])
                    X2.append(in_seq)
                    y.append(out_seq)
            
            # Make sure we have data to return
            if len(X1) == 0 or len(X2) == 0 or len(y) == 0:
                # If no data, create a small dummy batch to avoid errors
                # This is a fallback case to prevent generator errors
                dummy_feature = np.zeros((1, 2048))
                dummy_seq = np.zeros((1, max_length))
                dummy_out = np.zeros((1, vocab_size))
                yield [dummy_feature, dummy_seq], dummy_out
                continue
            
            # Convert to numpy arrays with proper shape for TensorFlow
            X1_array = np.array(X1)
            X2_array = np.array(X2)
            y_array = np.array(y)
            
            # yield the batch data as tensors
            yield [X1_array, X2_array], y_array
    
    # create the Transformer-based model
    def create_transformer_model(vocab_size, max_length):
        # Model configuration
        embed_dim = 256  # Embedding size for words
        ff_dim = 512     # Feed Forward dimension
        num_heads = 8    # Number of attention heads
        
        # Feature Extractor Inputs
        inputs1 = Input(shape=(2048,))  # Input for image features from InceptionV3
        fe1 = Dropout(0.5)(inputs1)
        fe2 = Dense(embed_dim, activation='relu')(fe1)
        
        # Repeat the feature vector to match sequence length
        # This is critical for making transformer work properly
        fe_repeated = RepeatVector(max_length)(fe2)
        
        # Sequence Inputs
        inputs2 = Input(shape=(max_length,))  # Input for text sequences
        se1 = Embedding(vocab_size, embed_dim, mask_zero=True)(inputs2)
        se2 = Dropout(0.5)(se1)
        
        # Combine inputs - now both have shape (batch_size, max_length, embed_dim)
        decoder1 = Add()([fe_repeated, se2])
        
        # Add transformer encoder blocks
        decoder2 = TransformerEncoderBlock(embed_dim, num_heads, ff_dim)(decoder1)
        decoder3 = TransformerEncoderBlock(embed_dim, num_heads, ff_dim)(decoder2)
        decoder4 = TransformerEncoderBlock(embed_dim, num_heads, ff_dim)(decoder3)
        
        # معالجة مشكلة عدم تطابق الأبعاد
        # الحل 1: استخدام GlobalAveragePooling1D لتقليل الأبعاد من (batch, seq_len, embed_dim) إلى (batch, embed_dim)
        # هذا يزيل بُعد تسلسل الكلمات ويعمل مع النماذج التي تتوقع مخرجات ثنائية الأبعاد
        pooled_output = GlobalAveragePooling1D()(decoder4)  # الآن الشكل (batch_size, embed_dim)
        
        # Output layer - طبقة مخرجات تناسب الأهداف ثنائية الأبعاد
        outputs = Dense(vocab_size, activation='softmax')(pooled_output)  # الشكل: (batch_size, vocab_size)
        
        # Create the model
        model = Model(inputs=[inputs1, inputs2], outputs=outputs)
        model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.001))
        
        return model
    
    # Define batch size and steps
    batch_size = 32
    if len(train) < batch_size:
        batch_size = len(train)
        print(f"Warning: Batch size adjusted to {batch_size} due to small dataset size")
    
    steps = len(train) // batch_size
    if steps == 0:
        steps = 1
        print(f"Warning: Steps set to 1 as len(train)={len(train)} is less than batch_size={batch_size}")
    
    # Create data generators
    train_generator = data_generator(train, mapping, features, tokenizer, max_length, vocab_size, batch_size)
    
    # Check if there's enough data to train
    if len(train) > 0 and len(features) > 0:
        # Create and train the model
        model = create_transformer_model(vocab_size, max_length)
        print(model.summary())
        
        # Define callbacks
        from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
        
        # checkpoint callback
        filepath = model_file
        checkpoint = ModelCheckpoint(filepath, monitor='loss', verbose=1, save_best_only=True, mode='min')
        
        # Add early stopping to avoid overfitting
        early_stopping = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)
        
        # Train the model
        print("\nTraining model...")
        try:
            # Create a tf.data.Dataset from the generator to fix output_signature issue
            import tensorflow as tf
            
            # Define output shapes and types for the dataset
            output_types = ((tf.float32, tf.int32), tf.float32)
            output_shapes = ((tf.TensorShape([None, 2048]), tf.TensorShape([None, max_length])), 
                            tf.TensorShape([None, vocab_size]))
            
            # Use from_generator with the correct signature
            try:
                # First try the simpler approach
                model.fit(
                    train_generator,
                    epochs=20,  # reduced for testing, increase for better results
                    steps_per_epoch=steps,
                    verbose=1,
                    callbacks=[checkpoint, early_stopping]
                )
            except Exception as e:
                print(f"Trying alternative training approach due to: {str(e)}")
                try:
                    # If direct generator fails, try with tf.data.Dataset
                    train_dataset = tf.data.Dataset.from_generator(
                        lambda: data_generator(train, mapping, features, tokenizer, max_length, vocab_size, batch_size),
                        output_types=output_types,
                        output_shapes=output_shapes
                    )
                    
                    # Use the dataset for training
                    model.fit(
                        train_dataset,
                        epochs=20,
                        steps_per_epoch=steps,
                        verbose=1,
                        callbacks=[checkpoint, early_stopping]
                    )
                except Exception as e2:
                    print(f"Error in alternative training approach: {str(e2)}")
                    print("Trying with a minimal batch to diagnose the issue...")
                    
                    # Create a small sample batch manually with correct shapes
                    # This is for debugging purposes to help fix shape issues
                    try:
                        # Get one batch from the generator
                        for inputs, targets in train_generator:
                            # Verify shapes
                            print(f"Input shapes: {[x.shape for x in inputs]}")
                            print(f"Target shape: {targets.shape}")
                            
                            # Try to train on just this one batch for 1 epoch
                            model.fit(
                                inputs, targets,
                                epochs=1,
                                verbose=1
                            )
                            
                            # If we get here, at least one batch works
                            print("Successfully trained on one batch")
                            break
                    except Exception as e3:
                        print(f"Error in diagnostic training: {str(e3)}")
            
            # تسجيل الطبقة المخصصة لتمكين حفظها وتحميلها
            from tensorflow.keras.utils import register_keras_serializable, get_custom_objects
            
            # تسجيل الطبقة المخصصة
            custom_objects = {
                'TransformerEncoderBlock': TransformerEncoderBlock
            }
            
            # إضافة الطبقة المخصصة إلى سجل الطبقات المخصصة
            get_custom_objects().update(custom_objects)
            
            # حفظ النموذج مع تحديد الطبقات المخصصة
            model.save(model_file, save_format='h5')
            print(f"Model saved to {model_file}")
            
        except Exception as train_error:
            print(f"Error during training: {str(train_error)}")
            # If training fails but we still want to provide functionality
            print("Training failed but continuing with limited functionality.")
    else:
        print("Not enough data to train the model. Please add images and captions.")

# function to generate index
def word_for_id(integer, tokenizer):
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None

# function to generate a caption for an image
def predict_caption(model, image_features, tokenizer, max_length):
    """Generate a caption for an image"""
    try:
        # seed the generation process
        in_text = 'startseq'
        
        # معالجة مصفوفة الميزات للتأكد من أن شكلها صحيح
        # نحتاج إلى مصفوفة من الشكل (batch_size, feature_dim)
        image = np.array(image_features)
        if len(image.shape) == 1:  # إذا كانت مصفوفة ذات بُعد واحد (feature_dim,)
            image = image.reshape(1, -1)  # تغيير الشكل إلى (1, feature_dim)
        
        # Add safety mechanism to prevent repetitive loops
        recent_words = []
        max_repetitions = 3  # Maximum allowed consecutive repetitions of the same word
        
        # iterate over the whole length of the sequence
        for i in range(max_length):
            # integer encode input sequence
            sequence = tokenizer.texts_to_sequences([in_text])[0]
            # pad input
            sequence = pad_sequences([sequence], maxlen=max_length)
            
            # predict next word - this requires special handling with the transformer model
            try:
                # The model outputs a tensor of shape (batch_size, max_length, vocab_size)
                yhat = model.predict([image, sequence], verbose=0)
                
                # We want to get the prediction for the last word in our input sequence
                # Find the position of the last word in the padded sequence
                last_word_position = min(len(sequence[0]) - 1, max_length - 1)
                
                # Get the predictions for that position
                word_preds = yhat[0, last_word_position, :]
                
                # Get the top 5 most likely words to add diversity
                top_indices = np.argsort(word_preds)[-5:][::-1]
                
                # Default to the best prediction
                yhat_idx = top_indices[0]
                word = word_for_id(yhat_idx, tokenizer)
                
                # If the best prediction would cause a repetition loop, try the next best predictions
                if len(recent_words) >= max_repetitions and all(w == word for w in recent_words[-max_repetitions:]):
                    print(f"Detected repetition loop with word '{word}', trying alternatives...")
                    for idx in top_indices[1:]:  # Try other candidates in the top 5
                        alt_word = word_for_id(idx, tokenizer)
                        if alt_word != word:  # Found a different word
                            word = alt_word
                            yhat_idx = idx
                            print(f"Selected alternative word: '{word}'")
                            break
                    
                    # If all top words are the same, force end the sequence
                    if len(recent_words) >= max_repetitions * 2 and all(w == word for w in recent_words[-max_repetitions:]):
                        print("Breaking repetition loop by forcing end of sequence")
                        word = 'endseq'
                
            except Exception as prediction_error:
                print(f"Error in prediction step: {str(prediction_error)}")
                
                # Try alternative approach for different model output shapes
                try:
                    # Reshape if needed - this handles models with different output shapes
                    if len(yhat.shape) == 3:  # (batch_size, max_length, vocab_size)
                        last_word_position = min(len(sequence[0]) - 1, yhat.shape[1] - 1)
                        yhat_idx = np.argmax(yhat[0, last_word_position, :])
                    else:  # (batch_size, vocab_size)
                        yhat_idx = np.argmax(yhat[0])
                    
                    # map integer to word
                    word = word_for_id(yhat_idx, tokenizer)
                except:
                    # If all else fails, return partial caption
                    print("Prediction failed, returning partial caption")
                    break
            
            # stop if we cannot map the word
            if word is None:
                break
            
            # Keep track of recent words for repetition detection
            recent_words.append(word)
                
            # append as input for generating the next word
            in_text += ' ' + word
            
            # stop if we predict the end of the sequence
            if word == 'endseq':
                break
                
        # Remove the startseq and endseq tokens
        caption = in_text.replace('startseq', '').replace('endseq', '').strip()
        
        # Detect repetition patterns in final caption and clean them up
        words = caption.split()
        if len(words) > 3:  # Only process if we have enough words
            # Remove excessive repetitions
            cleaned_words = []
            i = 0
            while i < len(words):
                word = words[i]
                cleaned_words.append(word)
                # Skip ahead if there are repetitions
                j = i + 1
                while j < len(words) and words[j] == word:
                    j += 1
                i = j
            caption = ' '.join(cleaned_words)
        
        # Failsafe: if caption is empty, return placeholder
        if not caption or caption.isspace():
            return "The model could not generate a caption for this image."
            
        return caption
        
    except Exception as e:
        print(f"Error in caption generation: {str(e)}")
        
        return "Error generating caption"

# function to evaluate model
def evaluate_model():
    """evaluate model performance using BLEU score"""
    try:
        from nltk.translate.bleu_score import corpus_bleu
        
        # مجموعة الاختبار ستنشأ من البيانات المتاحة
        test = []
        
        # First, ensure we have some features to evaluate on
        if not features or len(features) == 0:
            print("No features found for evaluation. Creating a small sample for testing...")
            # Create a small dummy feature set for testing
            dummy_feature = np.random.rand(1, 2048)
            dummy_id = 'dummy_test'
            features[dummy_id] = dummy_feature
            # Add a corresponding test caption
            if dummy_id not in mapping:
                mapping[dummy_id] = ['startseq this is a test caption endseq']
            # Add dummy_id to test set
            test.append(dummy_id)
        
        # Print diagnostic information about features and mapping
        print(f"Total features available: {len(features)}")
        print(f"Total captions available: {len(mapping)}")
        
        # Print some sample feature IDs for debugging
        print("Sample feature IDs:", list(features.keys())[:5])
        print("Sample mapping IDs:", list(mapping.keys())[:5])
        
        # Try to find potential matching issues
        features_without_ext = set()
        for key in features.keys():
            # Try removing file extensions if they exist
            if '.' in key:
                features_without_ext.add(key.split('.')[0])
            else:
                features_without_ext.add(key)
                
        # Check if removing extensions helps with matching
        overlap_without_ext = features_without_ext & set(mapping.keys())
        if len(overlap_without_ext) > len(set(features.keys()) & set(mapping.keys())):
            print("Warning: More matches found when removing file extensions from feature IDs!")
            print(f"Consider adjusting feature extraction to strip extensions from image IDs.")
            
        # validate with test data
        actual, predicted = list(), list()
        
        # Save our training data first to ensure we have something for evaluation
        if len(mapping) > 0 and len(features) > 0:
            save_to_both_paths(mapping, mapping_file, mapping_file_alt)
            save_to_both_paths(features, features_file)
            save_to_both_paths(params, params_file, params_file_alt)

        # Let's create a test set from the features we actually have
        available_ids = set(features.keys()) & set(mapping.keys())
        print(f"Found {len(available_ids)} images with both features and captions")
        if len(available_ids) > 0:
            # Use a small subset for testing to ensure we get results
            test = list(available_ids)[:min(10, len(available_ids))]
            print(f"Selected {len(test)} images for evaluation")
            
            for key in tqdm(test):
                try:
                    # get actual caption
                    captions = mapping[key]
                    
                    # predict caption for image
                    y_pred = predict_caption(model, features[key], tokenizer, max_length)
                    
                    # skip empty predictions
                    if not y_pred or y_pred.isspace():
                        print(f"Warning: Empty prediction for image '{key}'. Skipping.")
                        continue
                        
                    # split into words
                    actual_captions=[caption.split() for caption in captions]
                    y_pred = y_pred.split()
                    
                    # append to list
                    actual.append(actual_captions)
                    predicted.append(y_pred)
                except Exception as item_error:
                    print(f"Error processing test item '{key}': {str(item_error)}. Skipping.")
                    continue

            # calculate BLEU score if we have predictions
            if len(actual) > 0 and len(predicted) > 0:
                print(f"Evaluating on {len(actual)} test samples")
                try:
                    print("BLEU-1: %f" % corpus_bleu(actual, predicted, weights=(1.0, 0.0, 0.0, 0.0)))
                    print("BLEU-2: %f" % corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0.0, 0.0)))
                except Exception as bleu_error:
                    print(f"Error calculating BLEU score: {str(bleu_error)}")
            else:
                print("No valid test samples found for evaluation")
        else:
            print("No overlap between features and mapping. Cannot evaluate.")
    except Exception as e:
        print(f"error during model evaluation: {str(e)}")

# function to analyze image and display expected description
def generate_caption(image_name):
    """analyze image and display expected description"""
    global model, features, tokenizer, max_length, vocab_size
    
    try:
        # Check if model is loaded, if not, try to load it
        if model is None:
            try:
                if os.path.exists(model_file):
                    print(f"Loading model from {model_file}")
                    model = load_model(model_file, compile=True)
                    print("Model loaded successfully")
                else:
                    print(f"No model found at {model_file}. Creating a new model.")
                    # Make sure we have vocab_size and max_length
                    if vocab_size == 0 or max_length == 0:
                        if os.path.exists(params_file):
                            with open(params_file, 'rb') as f:
                                params = pickle.load(f)
                                max_length = params['max_length']
                                vocab_size = params['vocab_size']
                        else:
                            # Default values if params file not found
                            max_length = 40
                            vocab_size = 8500
                    
                    # Create a new model
                    model = create_transformer_model(vocab_size, max_length)
                    print("New model created, but not trained yet")
            except Exception as model_error:
                print(f"Error loading/creating model: {str(model_error)}")
        
        # Try to handle problematic characters in filenames
        try:
            # Check if the filename has encoding issues
            image_name.encode('ascii', 'strict')
        except UnicodeEncodeError:
            print(f"Warning: Image filename contains non-ASCII characters: {image_name[:10]}...")
            # Try to clean the filename (basic approach)
            image_name = ''.join(c for c in image_name if c.isalnum() or c in '._- ')
        
        # extract image id and file name
        try:
            image_id = image_name.split('.')[0]
        except:
            image_id = image_name
            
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
            return "النموذج غير مدرب. يرجى تشغيل model_transformer.py بشكل منفصل لتدريب النموذج أولا."
        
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
                clean_caption = "النموذج لم يتمكن من توليد وصف. يرجى تشغيل model_transformer.py بشكل منفصل لتدريب النموذج أولا."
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

# Run evaluation if this file is run directly
if __name__ == "__main__":
    # Define global model variable
    model = None
    
    # تسجيل الطبقة المخصصة لتمكين تحميل النموذج بشكل صحيح
    from tensorflow.keras.utils import get_custom_objects
    
    # تسجيل الطبقة المخصصة
    custom_objects = {
        'TransformerEncoderBlock': TransformerEncoderBlock
    }
    
    # إضافة الطبقة المخصصة إلى سجل الطبقات المخصصة
    get_custom_objects().update(custom_objects)
    
    # Try to load the model before evaluation
    try:
        if os.path.exists(model_file):
            print(f"Loading model from {model_file}")
            # تحميل النموذج مع تحديد الطبقات المخصصة
            model = load_model(model_file, custom_objects=custom_objects, compile=True)
            print("Model loaded successfully")
        else:
            print(f"No model found at {model_file}. Creating a new model.")
            # Create a new model with the current params
            model = create_transformer_model(vocab_size, max_length)
            print("New model created, but not trained yet")
    except Exception as model_error:
        print(f"Error loading model: {str(model_error)}")
        print("Creating a new model as fallback")
        model = create_transformer_model(vocab_size, max_length)
    
    print("Running model evaluation...")
    evaluate_model()
