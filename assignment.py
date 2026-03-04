import cv2
import numpy as np
import matplotlib.pyplot as plt
from tkinter import filedialog, Tk
import os

class ImageSteganography:
    def __init__(self):
        self.cover_image = None
        self.hidden_image = None
        self.watermarked_image = None
        self.recovered_image = None
    
    def read_image(self, path, is_grayscale=True):
        """Read image and convert to grayscale if needed"""
        img = cv2.imread(path)
        if img is None:
            raise ValueError(f"Could not read image at {path}")
        
        if is_grayscale and len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif not is_grayscale and len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        return img.astype(np.uint8)
    
    def display_image(self, img, title="Image", wait=True):
        """Display image using matplotlib"""
        plt.figure(figsize=(8, 6))
        if len(img.shape) == 2:
            plt.imshow(img, cmap='gray', vmin=0, vmax=255)
        else:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(title)
        plt.axis('off')
        plt.show()
        if wait:
            input("Press Enter to continue...")
    
    def hide_image(self, cover_path, hidden_path, output_path=None):
        """
        Hide hidden image inside cover image
        Equivalent to the MATLAB code:
        - Zero out last 4 bits of cover image
        - Embed 4 MSBs of hidden image into last 4 bits of cover
        """
        # Read images
        self.cover_image = self.read_image(cover_path)
        self.hidden_image = self.read_image(hidden_path)
        
        # Ensure images are the same size
        if self.cover_image.shape != self.hidden_image.shape:
            # Resize hidden image to match cover image
            self.hidden_image = cv2.resize(self.hidden_image, 
                                          (self.cover_image.shape[1], 
                                           self.cover_image.shape[0]))
            self.hidden_image = self.hidden_image.astype(np.uint8)
        
        # Create watermarked image as copy of cover
        self.watermarked_image = self.cover_image.copy()
        
        # Get dimensions
        height, width = self.watermarked_image.shape
        
        # Process each pixel
        for x in range(height):
            for y in range(width):
                # Step 1: Zero out last 4 bits of cover image (bits 1-4)
                cover_pixel = int(self.watermarked_image[x, y])
                
                # Clear bits 1-4 (0-based: bits 0-3)
                cover_pixel = cover_pixel & 0xF0  # 0xF0 = 11110000 in binary
                
                # Step 2: Get 4 MSBs from hidden image (bits 5-8)
                hidden_pixel = int(self.hidden_image[x, y])
                
                # Extract bits 5-8 (0-based: bits 4-7) and shift them to positions 0-3
                hidden_msbs = (hidden_pixel & 0xF0) >> 4  # 0xF0 = 11110000
                
                # Step 3: Embed into bits 1-4 of cover
                cover_pixel = cover_pixel | hidden_msbs
                
                # Ensure value is within uint8 range
                self.watermarked_image[x, y] = np.uint8(cover_pixel & 0xFF)
        
        # Save watermarked image
        if output_path:
            cv2.imwrite(output_path, self.watermarked_image)
            print(f"Watermarked image saved to: {output_path}")
        
        return self.watermarked_image
    
    def recover_image(self, watermarked_path, output_path=None):
        """
        Recover hidden image from watermarked image
        Equivalent to the MATLAB recovery code
        """
        # Read watermarked image
        self.watermarked_image = self.read_image(watermarked_path)
        
        # Create recovered image (will be all zeros initially)
        self.recovered_image = np.zeros_like(self.watermarked_image)
        
        # Get dimensions
        height, width = self.recovered_image.shape
        
        # Process each pixel
        for x in range(height):
            for y in range(width):
                pixel = int(self.watermarked_image[x, y])
                
                # Extract hidden bits from bits 1-4 (0-based: bits 0-3)
                hidden_lsbs = pixel & 0x0F  # 0x0F = 00001111
                
                # Shift to bits 5-8 (0-based: bits 4-7)
                recovered_pixel = hidden_lsbs << 4
                
                # Ensure value is within uint8 range
                self.recovered_image[x, y] = np.uint8(recovered_pixel & 0xFF)
        
        # Save recovered image
        if output_path:
            cv2.imwrite(output_path, self.recovered_image)
            print(f"Recovered image saved to: {output_path}")
        
        return self.recovered_image
    
    def hide_image_detailed(self, cover_path, hidden_path, output_path=None):
        """
        More detailed version showing each bit operation (like the MATLAB code)
        """
        # Read images
        self.cover_image = self.read_image(cover_path)
        self.hidden_image = self.read_image(hidden_path)
        
        # Ensure images are the same size
        if self.cover_image.shape != self.hidden_image.shape:
            self.hidden_image = cv2.resize(self.hidden_image, 
                                          (self.cover_image.shape[1], 
                                           self.cover_image.shape[0]))
            self.hidden_image = self.hidden_image.astype(np.uint8)
        
        # Create watermarked image as copy of cover
        self.watermarked_image = self.cover_image.copy()
        
        # Get dimensions
        height, width = self.watermarked_image.shape
        
        # Process each pixel (like MATLAB code)
        for x in range(height):
            for y in range(width):
                # Get pixel values
                cover_pixel = int(self.watermarked_image[x, y])
                hidden_pixel = int(self.hidden_image[x, y])
                
                # Clear bits 1-4 (set them to 0)
                # MATLAB: bitset(i(x,y), 1,0) through bitset(i(x,y), 4,0)
                for bit in range(4):  # bits 1-4 in MATLAB (0-3 in Python)
                    cover_pixel = cover_pixel & ~(1 << bit)
                
                # Get bits 5-8 from hidden image (bits 4-7 in Python)
                # MATLAB: bitget(j(x,y), 5) through bitget(j(x,y), 8)
                b5 = (hidden_pixel >> 4) & 1  # bit 5
                b6 = (hidden_pixel >> 5) & 1  # bit 6
                b7 = (hidden_pixel >> 6) & 1  # bit 7
                b8 = (hidden_pixel >> 7) & 1  # bit 8
                
                # Set bits 1-4 of cover with hidden image bits
                # MATLAB: bitset(i(x,y), 1,b5) through bitset(i(x,y), 4,b8)
                if b5:
                    cover_pixel = cover_pixel | (1 << 0)  # bit 1
                if b6:
                    cover_pixel = cover_pixel | (1 << 1)  # bit 2
                if b7:
                    cover_pixel = cover_pixel | (1 << 2)  # bit 3
                if b8:
                    cover_pixel = cover_pixel | (1 << 3)  # bit 4
                
                # Ensure value is within uint8 range
                self.watermarked_image[x, y] = np.uint8(cover_pixel & 0xFF)
        
        # Save watermarked image
        if output_path:
            cv2.imwrite(output_path, self.watermarked_image)
            print(f"Watermarked image saved to: {output_path}")
        
        return self.watermarked_image
    
    def recover_image_detailed(self, watermarked_path, output_path=None):
        """
        More detailed recovery showing each bit operation (like the MATLAB code)
        """
        # Read watermarked image
        self.watermarked_image = self.read_image(watermarked_path)
        
        # Create recovered image
        self.recovered_image = np.zeros_like(self.watermarked_image)
        
        # Get dimensions
        height, width = self.recovered_image.shape
        
        # Process each pixel (like MATLAB code)
        for x in range(height):
            for y in range(width):
                pixel = int(self.watermarked_image[x, y])
                
                # Extract bits 1-4 from watermarked image
                # MATLAB: bitget(i(x,y), 1) through bitget(i(x,y), 4)
                b5 = (pixel >> 0) & 1  # bit 1 contains hidden image bit 5
                b6 = (pixel >> 1) & 1  # bit 2 contains hidden image bit 6
                b7 = (pixel >> 2) & 1  # bit 3 contains hidden image bit 7
                b8 = (pixel >> 3) & 1  # bit 4 contains hidden image bit 8
                
                # Build recovered pixel starting from 0
                recovered = 0
                
                # Set bits 5-8 (MATLAB) which are bits 4-7 in Python
                # MATLAB: bitset(i(x,y), 5,b5) through bitset(i(x,y), 8,b8)
                if b5:
                    recovered = recovered | (1 << 4)  # bit 5
                if b6:
                    recovered = recovered | (1 << 5)  # bit 6
                if b7:
                    recovered = recovered | (1 << 6)  # bit 7
                if b8:
                    recovered = recovered | (1 << 7)  # bit 8
                
                # Clear bits 1-4 of recovered image (they should be 0)
                # MATLAB: bitset(i(x,y), 1,0) through bitset(i(x,y), 4,0)
                for bit in range(4):
                    recovered = recovered & ~(1 << bit)
                
                # Ensure value is within uint8 range
                self.recovered_image[x, y] = np.uint8(recovered & 0xFF)
        
        # Save recovered image
        if output_path:
            cv2.imwrite(output_path, self.recovered_image)
            print(f"Recovered image saved to: {output_path}")
        
        return self.recovered_image
    
    def compare_images(self, img1, img2, title1="Image 1", title2="Image 2"):
        """Display two images side by side for comparison"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        if len(img1.shape) == 2:
            ax1.imshow(img1, cmap='gray', vmin=0, vmax=255)
        else:
            ax1.imshow(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB))
        ax1.set_title(title1)
        ax1.axis('off')
        
        if len(img2.shape) == 2:
            ax2.imshow(img2, cmap='gray', vmin=0, vmax=255)
        else:
            ax2.imshow(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB))
        ax2.set_title(title2)
        ax2.axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def calculate_psnr(self, original, modified):
        """Calculate PSNR between two images"""
        if original.shape != modified.shape:
            modified = cv2.resize(modified, (original.shape[1], original.shape[0]))
        
        original = original.astype(float)
        modified = modified.astype(float)
        
        mse = np.mean((original - modified) ** 2)
        if mse == 0:
            return float('inf')
        
        max_pixel = 255.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
        return psnr
    
    def verify_recovery(self, original_hidden, recovered_hidden):
        """Verify if recovery was successful"""
        if original_hidden.shape != recovered_hidden.shape:
            recovered_hidden = cv2.resize(recovered_hidden, 
                                         (original_hidden.shape[1], 
                                          original_hidden.shape[0]))
        
        # Check if images are identical
        are_identical = np.array_equal(original_hidden, recovered_hidden)
        
        if not are_identical:
            # Calculate difference
            diff = cv2.absdiff(original_hidden, recovered_hidden)
            max_diff = np.max(diff)
            mean_diff = np.mean(diff)
            
            print(f"Images are not identical:")
            print(f"  Maximum difference: {max_diff}")
            print(f"  Mean difference: {mean_diff:.2f}")
            
            # Display difference map
            plt.figure(figsize=(8, 6))
            plt.imshow(diff, cmap='hot', vmin=0, vmax=255)
            plt.title("Difference Map")
            plt.colorbar()
            plt.show()
        
        return are_identical

def main():
    """Main function to demonstrate the steganography application"""
    stego = ImageSteganography()
    
    print("=" * 60)
    print("IMAGE STEGANOGRAPHY APPLICATION")
    print("=" * 60)
    print("\nChoose method:")
    print("1. Simple (using bit masking)")
    print("2. Detailed (exactly like MATLAB code)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    # File paths (modify these to match your image locations)
    cover_image_path = "11g.jpg"      # Visible image
    hidden_image_path = "22g.jpg"     # Image to hide
    watermarked_path = "watermarked.jpg"
    recovered_path = "recovered.jpg"
    
    try:
        # Display original images
        print("\n[LOADING] Reading images...")
        cover_img = stego.read_image(cover_image_path)
        hidden_img = stego.read_image(hidden_image_path)
        
        print(f"Cover image shape: {cover_img.shape}")
        print(f"Hidden image shape: {hidden_img.shape}")
        
        stego.compare_images(cover_img, hidden_img, "Cover Image", "Hidden Image")
        
        # Part 1: Hide image
        print("\n[STEP 1] Hiding image...")
        
        if choice == "1":
            watermarked = stego.hide_image(cover_image_path, hidden_image_path, watermarked_path)
        else:
            watermarked = stego.hide_image_detailed(cover_image_path, hidden_image_path, watermarked_path)
        
        print("✓ Image hidden successfully!")
        stego.display_image(watermarked, "Watermarked Image")
        
        # Part 2: Recover image
        print("\n[STEP 2] Recovering hidden image...")
        
        if choice == "1":
            recovered = stego.recover_image(watermarked_path, recovered_path)
        else:
            recovered = stego.recover_image_detailed(watermarked_path, recovered_path)
        
        print("✓ Image recovered successfully!")
        stego.display_image(recovered, "Recovered Hidden Image")
        
        # Part 3: Compare results
        print("\n[STEP 3] Analyzing results...")
        stego.compare_images(hidden_img, recovered, "Original Hidden", "Recovered Hidden")
        
        # Calculate quality metrics
        psnr_cover = stego.calculate_psnr(cover_img, watermarked)
        psnr_hidden = stego.calculate_psnr(hidden_img, recovered)
        
        print(f"\nQuality Metrics:")
        print(f"PSNR (Cover vs Watermarked): {psnr_cover:.2f} dB")
        print(f"PSNR (Original Hidden vs Recovered): {psnr_hidden:.2f} dB")
        
        if psnr_cover > 30:
            print("✓ Cover image quality: Good")
        else:
            print("⚠ Cover image quality: Acceptable")
        
        # Verify recovery accuracy
        print("\n[VERIFICATION] Checking recovery accuracy...")
        is_identical = stego.verify_recovery(hidden_img, recovered)
        
        if is_identical:
            print("✓ Perfect recovery! Hidden image reconstructed exactly.")
        else:
            print("⚠ Recovery has some differences (expected with 4-bit encoding)")
        
        print("\n" + "=" * 60)
        print("✓ Process completed successfully!")
        print("=" * 60)
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please ensure the image files exist in the current directory.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()