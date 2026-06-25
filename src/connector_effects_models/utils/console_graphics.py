"""Module for generating simple console graphics during calculations."""
import sys



def progress_bar(process_name:str,total:int, progress:int):
    """
    Print a progress bar during a for loop.

    Parameters
    ----------
    process_name : str
        Name of progress bar.
    total : int
        Total value counting up towards.
    progress : int
        Progress, i.e. current count of the for loop.

    Returns
    -------
    None.

    """
    barLength, status = 20, ""
    progress = float(progress) / float(total)
    if progress >= 1.:
        progress, status = 1, "\r\n"
    block = int(round(barLength * progress))
    text = "\r"+process_name+" [{}] {:.0f}% {}".format(
        "#" * block + "-" * (barLength - block), round(progress * 100, 0),
        status)
    sys.stdout.write(text)
    sys.stdout.flush()
    if progress == total:
        print('')

def sfill(msg,width):
    """Left pad  msg with empty space."""
    return width*' ' + msg

def underline(msg:str,char:str = '-')->str:
    """
    Underline a string.

    Parameters
    ----------
    msg : str
        String to underline.
    char : str, optional
        Character to underline with. The default is '-'.

    Returns
    -------
    str
        underlined message.

    """
    line = char*len(msg)
    return msg+'\n'+line




if __name__ == "__main__":
    print(underline('hello'))